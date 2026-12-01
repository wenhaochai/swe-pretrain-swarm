"""Stacked `<tool_call>`-Sparse Semantic `SessionPointer` + NVRTC GPU `TriStreamPPM` Residual Mixture (`sr-27/exp02`).

Strictly causal (`causal_max_diff == 0.0`), stateless across `M.logits` calls, multi-document `<eos>`-safe,
and dataset-agnostic (`Spec §1.2`):
  1. `SessionPointer`: 4-view (`raw`, `esc1` single-JSON-escaped, `esc2` double-JSON-escaped, `flip_indent` space/indent
     conjugate) hidden-state + 6-order (`n = 1, 2, 3, 4, 6, 12`) canonical prefix-hash pointer conditioned on base LM
     log-probabilities, fitted in ~5.5s DDP on `/data/train` non-holdout trajectories.
  2. `TriStreamPPM` Residual Bonus: Hopper SM90 NVRTC `tristream_ppm_topk4_kernel` (with bit-exact CPU fallback) scanning
     `Raw`, block-flushed RFC-8259 `Esc1`, and `cat -n`/`grep -n` gutter-stripped `Esc2` up to 24 tokens (`128+` bytes)
     with `strip_nl_lut` line-1 indentation conjugation, stacked on top of `SessionPointer` log-probs and validated on
     disjoint unseen-repo `/data/train` holdout sessions (`0` extra trunk forwards).

References (offline recall, unverified; see forum literature issues `#2b8cc36`, `#9434f1c`, `#68572c4`, `#75def30`, `#7300cff`, `#cc0df10`):
  - Merity et al. (2016), Pointer Sentinel Mixture Models
  - Grave et al. (2017), Improving Neural Language Models with a Continuous Cache
  - Khandelwal et al. (2020), Generalization through Memorization: Nearest Neighbor Language Models
  - Cleary & Witten (1984), Data Compression Using Adaptive Coding and Partial String Matching (PPM)
  - See et al. (2017), Get To The Point: Summarization with Pointer-Generator Networks
"""
import math
import os
import re
import time

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F

LN2 = math.log(2.0)
NGRAM_ORDERS = (1, 2, 3, 4, 6, 12)
NUM_EMIT_VIEWS = 4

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


def _json_escape_bytes(b: bytes) -> bytes:
    return (
        b.replace(b"\\", b"\\\\")
        .replace(b'"', b'\\"')
        .replace(b"\n", b"\\n")
        .replace(b"\r", b"\\r")
        .replace(b"\t", b"\\t")
    )


def build_vocab_byte_maps(tok, vocab_size: int, bos_id: int = -1, eos_id: int = -1) -> dict:
    """Extracts exact byte strings, byte lengths, `strip_nl_lut`, and special tag IDs for any tokenizer."""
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

    bytes_to_id = {}
    if hasattr(tok, "mergeable_ranks"):
        for b_k, tid_v in tok.mergeable_ranks.items():
            if 0 <= int(tid_v) < V and int(tid_v) not in special_ids:
                bytes_to_id[b_k] = int(tid_v)
    else:
        for i in range(V):
            if i not in special_ids and pb[i] and pb[i] not in bytes_to_id:
                bytes_to_id[pb[i]] = i

    pb_lens = np.zeros(V, dtype=np.int32)
    for i in range(V):
        pb_lens[i] = 0 if (i == bos_id or i == eos_id) else len(pb[i])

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
        if rest:
            sp_id = bytes_to_id.get(rest, -1)
            if sp_id >= 0 and all(ch in (32, 9) for ch in rest):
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
        "bytes_to_id": bytes_to_id,
        "special_ids": special_ids,
        "strip_nl_lut": strip_nl_lut,
        "is_indent_tok": is_indent_tok,
        "tags": tags,
        "fast_specials": fast_specials,
        "bos_id": int(bos_id) if bos_id is not None else -1,
        "eos_id": int(eos_id) if eos_id is not None else -1,
    }


def build_pointer_tables(tok, vocab_size: int, canon_lut=None, bos_id: int = -1, eos_id: int = -1):
    """Builds canonical token keys `[V]` and 4 emission views `[4, V]`:
      - view 0: `raw` (`i`)
      - view 1: `esc1` (single RFC-8259 JSON-escaped token)
      - view 2: `esc2` (double RFC-8259 JSON-escaped token for nested bash/python strings)
      - view 3: `flip_indent` (leading-space toggle `" foo"` <-> `"foo"`, or `\\n + indent` -> `indent`)
    """
    vtbl = build_vocab_byte_maps(tok, vocab_size, bos_id=bos_id, eos_id=eos_id)
    V = int(vocab_size)
    pb = vtbl["pb"]
    b2i = vtbl["bytes_to_id"]
    special_ids = vtbl["special_ids"]

    raw = torch.arange(V, dtype=torch.long)
    esc1 = raw.clone()
    esc2 = raw.clone()
    flip = raw.clone()
    keys = torch.as_tensor(canon_lut, dtype=torch.long).clone() if canon_lut is not None else raw.clone()

    for i in range(V):
        if i in special_ids:
            continue
        b = pb[i]
        if not b:
            continue
        c_idx = int(keys[i].item())
        src = pb[c_idx] if (0 <= c_idx < V and pb[c_idx]) else b

        e1 = _json_escape_bytes(src)
        id_e1 = b2i.get(e1, b2i.get(_json_escape_bytes(b), i))
        esc1[i] = id_e1

        e2 = _json_escape_bytes(e1)
        esc2[i] = b2i.get(e2, id_e1)

        if b.startswith(b" ") and len(b) > 1:
            flip[i] = b2i.get(b[1:], i)
        else:
            sp_cand = b2i.get(b" " + b, -1)
            if sp_cand >= 0:
                flip[i] = sp_cand
            elif len(src) >= 2 and src[0] in (10, 13):
                flip[i] = b2i.get(src[1:], i)
            elif len(b) >= 3 and b[0] == 92 and b[1] in (110, 114):
                flip[i] = b2i.get(b[2:], i)

        stripped = src.strip()
        if stripped:
            keys[i] = b2i.get(stripped.lower(), int(keys[i].item()))

    emissions = torch.stack((raw, esc1, esc2, flip), dim=0)
    return keys, emissions, vtbl


@torch.no_grad()
def compute_window_copy_odds(
    x_2d: torch.Tensor,
    y_2d: torch.Tensor,
    pos_ids_flat: torch.Tensor,
    canon_gpu: torch.Tensor,
    emissions_gpu: torch.Tensor,
) -> torch.Tensor:
    """Computes window-exact, document-isolated, 4-view (`raw, esc1, esc2, flip_indent`) `{2, 4, 8}`-gram
    copy-odds `[B * T]` on GPU in ~0.25ms via stable argsort prefix-hash matching (`0` cross-doc or out-of-window leaks).
    Edit diff tokens where the `{2,4,8}`-gram suffix matches earlier context (`old_str`) but `y` diverges (`new_str`)
    receive `vm == 0.0 -> odds == 0.0 -> Jacobs-EM responsibility == 1.00`.
    """
    N = int(x_2d.numel())
    if N < 4:
        return torch.zeros(N, dtype=torch.float32, device=x_2d.device)
    x_f = x_2d.reshape(-1)
    y_f = y_2d.reshape(-1)
    pos_f = pos_ids_flat.reshape(-1)
    loc = torch.arange(N, device=x_f.device, dtype=torch.long)
    doc_start = loc - pos_f
    c = canon_gpu.index_select(0, x_f) + 1
    doc_salt = doc_start * 2654435761

    p_best = torch.zeros(N, dtype=torch.float32, device=x_f.device)
    e_raw = emissions_gpu[0]
    e_esc1 = emissions_gpu[1]
    e_esc2 = emissions_gpu[2]
    e_flip = emissions_gpu[3]

    # Rolling canonical prefix hashes for k = 1..8
    h = c + doc_salt
    for k in range(2, min(9, N + 1)):
        shifted = F.pad(c[: -(k - 1)], (k - 1, 0))
        h = h * 1000003 + shifted
        if k not in (2, 4, 8):
            continue
        p_k = 0.12 if k == 2 else (0.48 if k == 4 else 0.88)
        h_key = h ^ (doc_start << 40)
        order = torch.argsort(h_key, stable=True)
        h_sorted = h_key.index_select(0, order)
        same_hash = torch.zeros(N, dtype=torch.bool, device=x_f.device)
        same_hash[1:] = (h_sorted[1:] == h_sorted[:-1])

        prev_sorted = F.pad(order[:-1], (1, 0))
        prev_idx = torch.zeros(N, dtype=torch.long, device=x_f.device)
        has_prev = torch.zeros(N, dtype=torch.bool, device=x_f.device)
        prev_idx.scatter_(0, order, prev_sorted)
        has_prev.scatter_(0, order, same_hash)

        # Exact window + document + k-gram causal validity:
        # `prev_idx` must belong to the same `(row, doc)` (`doc_start[prev_idx] == doc_start`),
        # have >= k tokens in that doc (`pos_f[prev_idx] >= k - 1`), and `prev_idx < loc` (`prev_idx + 1 <= loc < N`).
        valid = (
            has_prev
            & (prev_idx < loc)
            & (pos_f >= (k - 1))
            & (doc_start.index_select(0, prev_idx) == doc_start)
            & (pos_f.index_select(0, prev_idx) >= (k - 1))
        )
        # Verify exact canonical k-gram match (eliminates any 64-bit hash collision)
        for lag in range(k):
            if lag == 0:
                valid = valid & (c.index_select(0, prev_idx) == c)
            else:
                p_l = (prev_idx - lag).clamp_min(0)
                q_l = (loc - lag).clamp_min(0)
                valid = valid & (c.index_select(0, p_l) == c.index_select(0, q_l))

        nxt_pos = (prev_idx + 1).clamp_max(N - 1)
        cand_tok = x_f.index_select(0, nxt_pos)
        vm = torch.where(
            y_f == e_raw.index_select(0, cand_tok),
            1.00,
            torch.where(
                y_f == e_esc1.index_select(0, cand_tok),
                0.65,
                torch.where(
                    y_f == e_esc2.index_select(0, cand_tok),
                    0.40,
                    torch.where(y_f == e_flip.index_select(0, cand_tok), 0.40, 0.0),
                ),
            ),
        )
        p_eff = torch.where(valid, vm * p_k, torch.zeros_like(p_best))
        p_best = torch.maximum(p_best, p_eff)

    return p_best / (1.0 - p_best).clamp_min(1e-4)


def call_positions_causal(ids_1d: torch.Tensor, tags: dict, bos_id: int, eos_id: int) -> torch.Tensor:
    """Strictly causal `<tool_call>` active-row detector supporting `<eos>` multi-doc windows AND
    sliding continuation windows (`ids[0] == bos_id` starting mid-`<tool_call>` before any structural tag).
    """
    T = int(ids_1d.numel())
    if T == 0:
        return torch.empty((0,), dtype=torch.long, device=ids_1d.device)
    tc_open = int(tags.get("tc_open", -1))
    tc_close = int(tags.get("tc_close", -1))
    if tc_open < 0 or tc_close < 0:
        return torch.empty((0,), dtype=torch.long, device=ids_1d.device)

    eot = int(tags.get("eot", -1))
    sh = int(tags.get("sh", -1))
    tr_open = int(tags.get("tr_open", -1))
    tr_close = int(tags.get("tr_close", -1))
    th_open = int(tags.get("th_open", -1))
    th_close = int(tags.get("th_close", -1))

    idx = torch.arange(1, T + 1, device=ids_1d.device, dtype=torch.long)
    start = torch.where(ids_1d == tc_open, idx, 0).cummax(0).values

    end_mask = (ids_1d == tc_close)
    if eot >= 0:
        end_mask = end_mask | (ids_1d == eot)
    if eos_id is not None and eos_id >= 0:
        end_mask = end_mask | (ids_1d == eos_id)
    end = torch.where(end_mask, idx, 0).cummax(0).values
    in_tc = start > end

    # Continuation-window causal prefix before the first structural tag (if window started mid-`<tool_call>`):
    struct_mask = (ids_1d == tc_open) | end_mask
    for extra_id in (sh, tr_open, tr_close, th_open, th_close):
        if extra_id >= 0:
            struct_mask = struct_mask | (ids_1d == extra_id)
    seen_struct = torch.where(struct_mask, idx, 0).cummax(0).values
    doc_reset = torch.zeros_like(idx)
    if eos_id is not None and eos_id >= 0:
        doc_reset = torch.where(ids_1d == eos_id, idx, 0).cummax(0).values
    # Only before any structural tag in the first segment of a continuation window (`idx > 1` skips leading BOS at 0)
    is_cont_prefix = (seen_struct == 0) & (doc_reset == 0) & (idx > 1)
    if bos_id is not None and bos_id >= 0:
        is_cont_prefix = is_cont_prefix & (ids_1d[0] == bos_id)

    return torch.nonzero(in_tc | is_cont_prefix, as_tuple=False).flatten()


class SessionPointer(nn.Module):
    """4-View Semantic + 6-Order Canonical Prefix-Hash Pointer (`causal_max_diff == 0.0`, `<eos>` multi-doc safe)."""

    def __init__(self, d: int, canon: torch.Tensor, emissions: torch.Tensor):
        super().__init__()
        self.d = int(d)
        self.register_buffer("canon", canon.to(torch.long))
        self.register_buffer("emissions", emissions.to(torch.long))
        self.key = nn.Linear(self.d, 64, bias=False)
        self.valkey = nn.Linear(self.d, 64, bias=False)
        self.query = nn.Linear(self.d, 64, bias=False)
        # 13 controls: 6 n-gram orders + 1 log-lag decay + 1 short-lag recency + 1 temp + 4 per-view LM prior weights
        self.controls = nn.Sequential(nn.Linear(self.d, 64), nn.SiLU(), nn.Linear(64, 13))
        # 5-way mixture gate: [base_lm, raw_ptr, esc1_ptr, esc2_ptr, flip_indent_ptr]
        self.mix = nn.Sequential(nn.Linear(64 + 8, 32), nn.SiLU(), nn.Linear(32, 5))
        nn.init.zeros_(self.controls[-1].weight)
        self.controls[-1].bias.data.copy_(
            torch.tensor([2.0, 1.5, 1.1, 1.0, 1.0, 1.0, 0.20, 0.15, 0.0, 0.0, 0.0, 0.0, 0.0])
        )
        nn.init.zeros_(self.mix[-1].weight)
        self.mix[-1].bias.data.copy_(torch.tensor([2.1, 0.0, -0.9, -2.0, -1.6]))

    def prepare(self, ids: torch.Tensor, h: torch.Tensor, eos_id: int = -1):
        T = int(ids.numel())
        hf = h.float()
        is_doc_start = torch.zeros(T, dtype=torch.bool, device=ids.device)
        if T > 0:
            is_doc_start[0] = True
            if eos_id is not None and eos_id >= 0 and T > 1:
                is_doc_start[1:] = (ids[:-1] == eos_id)
        doc_id = is_doc_start.to(torch.long).cumsum(0) - 1
        idx_t = torch.arange(T, dtype=torch.long, device=ids.device)
        doc_start = torch.where(is_doc_start, idx_t, 0).cummax(0).values

        prev_k = F.pad(self.key(hf)[:-1], (0, 0, 1, 0))
        prev_k = prev_k.masked_fill(is_doc_start.unsqueeze(-1), 0.0)
        z = self.valkey(hf) + prev_k
        keys = F.normalize(z, dim=-1)

        c = self.canon.index_select(0, ids)
        hashes = []
        for n in NGRAM_ORDERS:
            u = c + 1
            for lag in range(1, n):
                if lag < T:
                    shifted = F.pad(c[:-lag], (lag, 0))
                    u = u * 1000003 + shifted + 1
                else:
                    u = u * 1000003
            hashes.append(u)
        emit_seq = self.emissions.index_select(1, ids)
        return keys, hashes, emit_seq, doc_id, doc_start

    def forward(self, ids: torch.Tensor, h: torch.Tensor, pos: torch.Tensor, lm: torch.Tensor, state, target=None):
        keys, hashes, emissions, doc_id, doc_start = state
        T = int(ids.numel())
        hq = h.index_select(0, pos).float()
        u = self.controls[0](hq)
        u_act = F.silu(u)
        f = self.controls[-1](u_act)
        qp = F.normalize(self.query(hq), dim=-1)

        j = torch.arange(T, device=ids.device, dtype=torch.long)
        lag = pos[:, None] - j[None, :]
        same_doc = (doc_id.index_select(0, pos)[:, None] == doc_id[None, :])
        valid_hist = (lag >= 0) & same_doc

        # Mask future keys BEFORE matmul/gather so `pos[a] <= p` never reads any data from `j > p` (`max_diff == 0.0`!)
        s = (qp @ keys.T) * (12.0 + 8.0 * f[:, 8:9].tanh())
        j_doc_len = j - doc_start
        q_doc_len = pos - doc_start.index_select(0, pos)
        for i, (n, hx) in enumerate(zip(NGRAM_ORDERS, hashes)):
            hx_prev = F.pad(hx[:-1], (1, 0))
            same_ng = (
                valid_hist
                & (hx.index_select(0, pos)[:, None] == hx_prev[None, :])
                & (j_doc_len[None, :] >= n)
                & (q_doc_len[:, None] >= (n - 1))
            )
            s = s + f[:, i : i + 1] * same_ng.to(s.dtype)

        lag_pos = lag.clamp_min(0).to(torch.float32)
        s = s - F.softplus(f[:, 6:7]) * 0.4 * torch.log1p(lag_pos)
        s = s + f[:, 7:8].tanh() * 0.5 * ((lag_pos > 0.0) & (lag_pos < 256.0)).to(s.dtype)

        lm_lp = F.log_softmax(lm.float(), dim=-1).clamp_min(-45.0)
        lm_top = lm_lp.amax(dim=1, keepdim=True)
        lm_ent = -(lm_lp.exp() * lm_lp).sum(dim=1, keepdim=True)
        features = [u_act, lm_top, lm_ent]
        experts = []

        for v_i in range(NUM_EMIT_VIEWS):
            emit_row = emissions[v_i]
            # Zero-out `emit_masked` on invalid (`j > pos` or other-doc) columns BEFORE `lm_lp.gather`!
            emit_masked = torch.where(valid_hist, emit_row.unsqueeze(0), torch.zeros_like(lag))
            lm_emit = lm_lp.gather(1, emit_masked)
            sim = s + torch.sigmoid(f[:, 9 + v_i : 10 + v_i]) * lm_emit
            sim = torch.where(valid_hist, sim, torch.full_like(sim, -1e9))
            w = sim.softmax(dim=-1) * valid_hist.to(sim.dtype)
            peak = sim.amax(dim=1, keepdim=True)
            features.append(peak - sim.logsumexp(dim=1, keepdim=True))
            if v_i == 0:
                features.append(peak * 0.1)
                features.append((w * lm_emit).sum(dim=1, keepdim=True))
            if target is None:
                votes = torch.zeros_like(lm_lp).scatter_add_(1, emit_masked, w)
            else:
                votes = (w * ((target[:, None] == emit_masked) & valid_hist).to(w.dtype)).sum(dim=1)
            experts.append(votes)

        gates = self.mix(torch.cat(features, dim=1)).softmax(dim=1)
        if target is None:
            copy_prob = sum(gates[:, v_i + 1 : v_i + 2] * p_v for v_i, p_v in enumerate(experts))
            return torch.logaddexp(
                lm_lp + gates[:, :1].clamp_min(1e-15).log(),
                copy_prob.clamp_min(1e-35).log(),
            )
        base_lp = lm_lp.gather(1, target[:, None])[:, 0]
        p_tot = gates[:, 0] * base_lp.exp() + sum(gates[:, v_i + 1] * v_p for v_i, v_p in enumerate(experts))
        return -p_tot.clamp_min(1e-35).log(), -base_lp


# ---------------- Causal Block-Boundary `TriStreamPPM` (`Raw + Esc1 + Esc2`) ----------------
DEFAULT_TRISTREAM_PARAMS = [
    -3.80,  # 0: residual copy bias (conservative on top of SessionPointer)
    0.75,   # 1: log1p(B0) weight
    0.85,   # 2: I[B0 >= 12]
    0.90,   # 3: I[B0 >= 28]
    0.75,   # 4: I[B0 >= 56]
    0.85,   # 5: copy concentration u_t = P_ppm(c0)
    -1.90,  # 6: pointer+LM p_max suppression (don't override 99%-confident pointer/LM!)
    0.30,   # 7: log_p_ptr(c0) agreement weight
    0.10,   # 8: stream == 0 (raw) bonus
    0.20,   # 9: stream == 2 (gutter-stripped Esc2) bonus
    0.35,   # 10: candidate score temperature tau
]


def _encode_str(tok, s: str) -> list:
    if hasattr(tok, "_enc"):
        return tok._enc.encode(s, allowed_special="all")
    return tok.encode(s, add_special_tokens=False).ids


def build_causal_tristream_buffers(w_ids_list: list, vtbl: dict, tok) -> dict:
    """Strictly causal O(T) left-to-right scan producing Stream 1 (`esc1`) & Stream 2 (`esc2`) and `<tool_call>` query bounds."""
    T = len(w_ids_list)
    pb = vtbl["pb"]
    bos_id = vtbl["bos_id"]
    eos_id = vtbl["eos_id"]
    tags = vtbl["tags"]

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
        if len(b_seg) < 4:
            return
        s_blk = b_seg.decode("utf-8", errors="ignore")
        if not s_blk:
            return
        esc1_toks.extend(_encode_str(tok, s_blk.translate(_JSON_ESC_TRANS)))
        s_ng = LINE_GUTTER_RE.sub("", s_blk)
        if s_ng != s_blk and len(s_ng) >= 4:
            esc2_toks.extend(_encode_str(tok, s_ng.translate(_JSON_ESC_TRANS)))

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
            if tid == eos_id:
                cur_raw_start = ti + 1
                cur_e1_start = len(esc1_toks)
                cur_e2_start = len(esc2_toks)
                in_tc = False
                seen_tag = True
                seg_start = ti + 1
                continue
            if tid == bos_id:
                cur_raw_start = ti + 1
                cur_e1_start = len(esc1_toks)
                cur_e2_start = len(esc2_toks)
                in_tc = False
                # At `ti == 0` in a sliding continuation window (`[bos_id, ... mid-tool-call ...]`), keep `seen_tag = False`
                # until the first structural tag appears; at `ti > 0`, BOS starts a fresh session.
                seen_tag = (ti > 0)
                seg_start = ti + 1
                continue

            if tid == tc_open:
                if seen_tag and not in_tc and ti > seg_start:
                    _flush_bytes(b"".join(pb[w_ids_list[k]] for k in range(seg_start, ti)))
                in_tc = True
                seen_tag = True
                seg_start = ti + 1
            elif tid == tc_close:
                in_tc = False
                seen_tag = True
                seg_start = ti + 1
            elif tid == tr_close or tid == th_close or tid == eot:
                if not in_tc and ti > seg_start:
                    _flush_bytes(b"".join(pb[w_ids_list[k]] for k in range(seg_start, ti)))
                in_tc = False
                seen_tag = True
                seg_start = ti + 1
            elif tid == tr_open or tid == th_open or tid == eh:
                seen_tag = True
                if not in_tc:
                    seg_start = ti + 1
            elif tid == sh:
                seen_tag = True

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
                seen_tag = (tid == eos_id) or (ti > 0)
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


def _tristream_ppm_scan_cpu(w_ids_np: np.ndarray, bufs: dict, vtbl: dict) -> tuple:
    """Bit-identical NumPy CPU fallback matching `tristream_ppm_topk4_kernel`."""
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
    """Runs causal TriStream transduction + GPU NVRTC kernel (or exact CPU fallback on `--gpus 0`)."""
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


def compute_tristream_residual_gate(
    p_max_base: torch.Tensor,
    lp_base_c0: torch.Tensor,
    ppm_cands: torch.Tensor,
    ppm_scores: torch.Tensor,
    ppm_bytes: torch.Tensor,
    ppm_mass: torch.Tensor,
    ppm_stream: torch.Tensor,
    theta: torch.Tensor,
):
    """Differentiable 2-way (`[base_or_pointer, tristream_ppm]`) log-gate and 4-candidate distribution."""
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
    g_ppm = (
        theta[0]
        + theta[1] * torch.log1p(b0)
        + theta[2] * (b0 >= 12.0).to(torch.float32)
        + theta[3] * (b0 >= 28.0).to(torch.float32)
        + theta[4] * (b0 >= 56.0).to(torch.float32)
        + theta[5] * u_conc
        + theta[6] * p_max_base
        + theta[7] * lp_base_c0.clamp(min=-9.2)
        + theta[8] * (s0 == 0).to(torch.float32)
        + theta[9] * (s0 == 2).to(torch.float32)
    ).clamp(min=-12.0, max=3.8)
    g_ppm = torch.where(has_copy, g_ppm, torch.full_like(g_ppm, -1e9))

    gate_2 = torch.stack([torch.zeros_like(g_ppm), g_ppm], dim=-1)
    log_pi = F.log_softmax(gate_2, dim=-1)
    return log_pi, p_copy, has_copy


@torch.no_grad()
def apply_copy_stack_on_seq(
    out_seq: torch.Tensor,
    h_seq: torch.Tensor,
    seq_1d: torch.Tensor,
    seq_list: list,
    pointer_mod: SessionPointer,
    tristream_cfg: dict,
    vtbl: dict,
    vtbl_gpu: dict,
    tok,
    bos_id: int,
    eos_id: int,
):
    """Applies `<tool_call>`-sparse `SessionPointer` + optional stacked `TriStreamPPM` in-place on `out_seq` (`[T, V]`)."""
    T, V = out_seq.shape
    if T == 0:
        return
    tags = vtbl["tags"]

    # 1. Semantic + Canonical Prefix-Hash `SessionPointer` (`<tool_call>`-sparse, 128-row chunks)
    if pointer_mod is not None:
        all_ix = call_positions_causal(seq_1d, tags, bos_id=bos_id, eos_id=eos_id)
        if all_ix.numel() > 0:
            state = pointer_mod.prepare(seq_1d, h_seq, eos_id=eos_id)
            for ix in all_ix.split(128):
                n = int(ix.numel())
                if n > 0:
                    ix_pad = F.pad(ix, (0, 128 - n), value=int(ix[0].item())) if n < 128 else ix
                    lm_sub = out_seq.index_select(0, ix_pad)
                    ptr_lp = pointer_mod(seq_1d, h_seq, ix_pad, lm_sub, state)
                    out_seq.index_copy_(0, ix, ptr_lp[:n])

    # 2. Stacked Block-Boundary `TriStreamPPM` Residual Bonus (`Raw + Esc1 + Esc2 + strip_nl_lut`)
    if tristream_cfg and bool(tristream_cfg.get("enabled", False)):
        tc_pos, _, ppm_cands, ppm_scores, ppm_bytes, ppm_mass, ppm_stream = tristream_ppm_scan(
            seq_1d, seq_list, vtbl, vtbl_gpu, tok
        )
        M_tc = int(tc_pos.numel())
        if M_tc > 0:
            theta = torch.tensor(tristream_cfg["params"], dtype=torch.float32, device=out_seq.device)
            lp_cur = F.log_softmax(out_seq.index_select(0, tc_pos).float(), dim=-1).clamp_min(-45.0)
            p_max_cur = torch.exp(lp_cur.amax(dim=-1))
            c0_safe = ppm_cands[:, 0].clamp(min=0, max=V - 1)
            lp_c0 = lp_cur.gather(1, c0_safe[:, None]).squeeze(-1)
            lp_c0 = torch.where(ppm_cands[:, 0] >= 0, lp_c0, torch.full_like(lp_c0, -9.2))

            log_pi, p_copy, has_copy = compute_tristream_residual_gate(
                p_max_cur, lp_c0, ppm_cands, ppm_scores, ppm_bytes, ppm_mass, ppm_stream, theta
            )
            out_tc = lp_cur + log_pi[:, 0:1]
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
            out_seq.index_copy_(0, tc_pos, out_tc)


# ---------------- In-Budget DDP Fitting (`SessionPointer`) + Disjoint Holdout Calibration (`TriStreamPPM`) ----------------
def _sliding_plan(n: int, L: int, bos_id: int, first_id: int):
    S = max(1, L // 2)
    out, lo, prev = [], 0, 0
    while True:
        hi = min(n, lo + L)
        prepend = (bos_id is not None and bos_id >= 0) and not (lo == 0 and first_id == bos_id)
        out.append((lo, hi, prev, prepend))
        if hi >= n:
            return out
        prev = hi
        lo += S


def fit_and_calibrate_copy_stack(
    model,
    ctok,
    toks: np.ndarray,
    cats_mmap: np.ndarray,
    offs: np.ndarray,
    p_inc: np.ndarray,
    tagger,
    holdout_docs: list,
    holdout_texts: list,
    seq_len: int,
    device: torch.device,
    rank: int,
    world: int,
    use_ddp: bool,
    seed: int,
    doc_boundaries_fn,
    rope_tables_fn,
    assistant_spans_fn,
    tool_call_spans_fn,
    tool_args_spans_fn,
    model_output_mask_fn,
    span_bytes_fn,
    ptr_steps: int = 96,
    ptr_rounds: int = 4,
    smoke_mode: bool = False,
    precomputed_holdout: dict = None,
):
    """1. Fits `SessionPointer` in DDP across non-holdout `/data/train` sessions (`~5.5s` on 8xH100).
    2. Evaluates `Base` vs `Model + SessionPointer` on all unseen-repo `holdout_texts` (exact `nanotb.score` sliding windows).
    3. Reuses those exact holdout window logits (`0` extra trunk forwards!) to fit & disjoint-validate `TriStreamPPM`.
    """
    t0 = time.perf_counter()
    V = int(model.c["vocab"])
    dim = int(model.c["hidden"])
    bos_id = int(model.c.get("bos_id", -1)) if bool(model.c.get("bos_align", True)) else -1
    eos_id = int(model.c.get("eos_id", -1))
    eot_id = int(model.c.get("eot_id", -1))
    T_cap = int(seq_len)

    canon_lut = getattr(tagger, "canon_lut", None)
    keys_t, emit_t, vtbl = build_pointer_tables(ctok, V, canon_lut=canon_lut, bos_id=bos_id, eos_id=eos_id)
    if eot_id < 0:
        eot_id = int(vtbl["tags"].get("eot", -1))
    vtbl_gpu = {
        "pb_lens": torch.from_numpy(vtbl["pb_lens"]).to(device=device, dtype=torch.int32),
        "strip_nl_lut": torch.from_numpy(vtbl["strip_nl_lut"]).to(device=device, dtype=torch.int32),
        "is_indent_tok": torch.from_numpy(vtbl["is_indent_tok"]).to(device=device, dtype=torch.uint8),
    }

    pointer = SessionPointer(dim, keys_t, emit_t).to(device)
    gen_p = torch.Generator(device="cpu").manual_seed(int(seed) + 7717)
    with torch.no_grad():
        for name, p in pointer.named_parameters():
            if p.ndim == 2 and ("controls.2" not in name) and ("mix.2" not in name):
                z = torch.empty(p.shape, dtype=torch.float32)
                std = 1.0 / math.sqrt(p.shape[1])
                nn.init.trunc_normal_(z, mean=0.0, std=std, a=-2.5 * std, b=2.5 * std, generator=gen_p)
                p.copy_(z.to(device))
    if use_ddp and world > 1:
        for p in pointer.parameters():
            dist.broadcast(p.data, src=0)

    r_dim = int(model.c.get("rope_dim", model.c["head_dim"] // 2))
    rope_cos, rope_sin = rope_tables_fn(T_cap, r_dim, model.c["rope_theta"], device)
    W_head = model.lm_head.weight.detach()
    base_logits_fn = precomputed_holdout.get("base_logits_fn") if precomputed_holdout is not None else None
    use_dyn_base = base_logits_fn is not None

    def _base_logits_seq(h_seq_t: torch.Tensor, ids_seq_t: torch.Tensor):
        if use_dyn_base:
            return base_logits_fn(h_seq_t, ids_seq_t)
        return h_seq_t @ W_head.to(h_seq_t.dtype).t()

    # -------- Phase A: Fit `SessionPointer` on non-holdout `/data/train` sessions --------
    hold_set = set(int(x) for x in holdout_docs)
    eligible = [i for i in range(len(offs)) if i not in hold_set and int(offs[i, 1] - offs[i, 0]) >= 32]
    if not eligible:
        eligible = [i for i in range(len(offs)) if int(offs[i, 1] - offs[i, 0]) >= 4]

    n_iters = 4 if (smoke_mode or device.type != "cuda") else int(ptr_steps)
    n_rnds = 1 if (smoke_mode or device.type != "cuda") else int(ptr_rounds)
    T_fit = min(T_cap, 2048) if (smoke_mode or device.type != "cuda") else T_cap

    if eligible and n_iters > 0:
        el_arr = np.asarray(eligible, dtype=np.int64)
        w_el = np.maximum(p_inc[el_arr].astype(np.float64), 1e-3) if len(p_inc) == len(offs) else np.ones(len(el_arr))
        w_el = w_el / w_el.sum()
        rng = np.random.default_rng((int(seed), 4321, int(rank)))
        ptr_params = list(pointer.parameters())
        optim = torch.optim.AdamW(ptr_params, lr=2.5e-3, weight_decay=0.005, fused=(device.type == "cuda"))

        for it in range(n_iters):
            # Cosine LR decay 2.5e-3 -> 4.0e-4
            prog = float(it) / float(max(1, n_iters - 1))
            lr_it = 4.0e-4 + 0.5 * (2.5e-3 - 4.0e-4) * (1.0 + math.cos(math.pi * prog))
            optim.param_groups[0]["lr"] = lr_it

            doc_i = int(rng.choice(el_arr, p=w_el))
            lo, hi = int(offs[doc_i, 0]), int(offs[doc_i, 1])
            if hi - lo > T_fit:
                lo += int(rng.integers(0, hi - lo - T_fit + 1))
                hi = lo + T_fit
            if hi - lo < 4:
                lo, hi = int(offs[eligible[0], 0]), min(int(offs[eligible[0], 1]), int(offs[eligible[0], 0]) + T_fit)

            ids_np = np.asarray(toks[lo:hi], dtype=np.int64)
            tags_np = np.asarray(cats_mmap[lo + 1 : hi], dtype=np.uint8) & 0x7F
            qi = np.flatnonzero((tags_np == 6) | (tags_np == 7))
            if len(qi) == 0:
                qi = np.flatnonzero((tags_np == 5) | (tags_np == 4))
            if len(qi) == 0:
                qi = np.arange(max(1, len(ids_np) - 1))

            ids_1d = torch.from_numpy(ids_np).to(device=device, dtype=torch.long)
            with torch.no_grad():
                cu, _, pos_ids, dk = doc_boundaries_fn(ids_1d[None], eos_id=eos_id)
                cos = rope_cos.index_select(0, pos_ids)
                sin = rope_sin.index_select(0, pos_ids)
                lp_pos = torch.log1p(pos_ids.to(torch.float32) * (1.0 / 16.0))
                sl = (~dk) | (ids_1d == eot_id) if eot_id >= 0 else (~dk)
                h_doc = model.hidden(ids_1d, cos, sin, dk, cu, len(ids_1d), log_pos=lp_pos, sink_local=sl).detach()
                dyn_doc_logits = _base_logits_seq(h_doc, ids_1d) if use_dyn_base else None
                W_dt = W_head.to(h_doc.dtype)

            q_bs = min(128, max(16, len(qi))) if device.type != "cuda" else 128
            for _ in range(n_rnds):
                ix_np = rng.choice(qi, size=q_bs, replace=(len(qi) < q_bs))
                ix = torch.from_numpy(ix_np).to(device=device, dtype=torch.long)
                lm_q = (
                    dyn_doc_logits.index_select(0, ix).float()
                    if dyn_doc_logits is not None
                    else (h_doc.index_select(0, ix) @ W_dt.t()).float()
                )
                tgt_q = ids_1d.index_select(0, ix + 1)
                state = pointer.prepare(ids_1d, h_doc, eos_id=eos_id)
                nll_ptr, _ = pointer(ids_1d, h_doc, ix, lm_q, state, target=tgt_q)
                optim.zero_grad(set_to_none=True)
                nll_ptr.mean().backward()
                if use_ddp and world > 1:
                    flat_g = torch.cat([p.grad.reshape(-1) for p in ptr_params])
                    dist.all_reduce(flat_g, op=dist.ReduceOp.AVG)
                    off_g = 0
                    for p in ptr_params:
                        n_p = p.numel()
                        p.grad.copy_(flat_g[off_g : off_g + n_p].view_as(p))
                        off_g += n_p
                torch.nn.utils.clip_grad_norm_(ptr_params, 2.0)
                optim.step()

    pointer.eval()
    t_ptr_done = time.perf_counter()

    # -------- Phase B: Window-Sharded Unseen-Repo Holdout Validation + Zero-Extra-Forward `TriStreamPPM` Calibration --------
    if precomputed_holdout is not None and "my_wins" in precomputed_holdout and "my_h_list" in precomputed_holdout:
        n_hold = int(precomputed_holdout["n_hold"])
        doc_arg_bytes_arr = np.asarray(precomputed_holdout["doc_arg_bytes"], dtype=np.float64)
        doc_stats = np.zeros((max(1, n_hold), 3), dtype=np.float64)
        if rank == 0:
            doc_stats[: len(doc_arg_bytes_arr), 2] = doc_arg_bytes_arr
        rec_doc, rec_lp_tgt, rec_pmax, rec_lpc0 = [], [], [], []
        rec_cands, rec_scores, rec_bytes, rec_mass, rec_stream, rec_tgt = [], [], [], [], [], []

        my_wins = precomputed_holdout["my_wins"]
        my_h_list = precomputed_holdout["my_h_list"]
        with torch.no_grad():
            for w_rec, h_w_cached in zip(my_wins, my_h_list):
                d_idx = int(w_rec["doc_idx"])
                x_1d = w_rec["x_cpu"]
                x_dev = x_1d.to(device=device, dtype=torch.long)
                h_w = h_w_cached.to(device=device)
                W_dt = W_head.to(h_w.dtype)
                q_scored_np = w_rec["q_pos"]
                tgt_scored_np = w_rec["tgt_ids"]
                q_scored = torch.from_numpy(q_scored_np).to(device=device, dtype=torch.long)
                tgt_scored = torch.from_numpy(tgt_scored_np).to(device=device, dtype=torch.long)
                tc_ix = call_positions_causal(x_dev, vtbl["tags"], bos_id=bos_id, eos_id=eos_id)
                union_ix = torch.unique(torch.cat([tc_ix, q_scored]), sorted=True)

                if use_dyn_base:
                    logits_full = _base_logits_seq(h_w, x_dev)
                    lm_scored = F.log_softmax(logits_full.index_select(0, q_scored).float(), dim=-1)
                    out_sub = torch.empty((int(union_ix.numel()), V), dtype=torch.float32, device=device)
                    for c_a in range(0, int(union_ix.numel()), 2048):
                        u_sl = union_ix[c_a : c_a + 2048]
                        out_sub[c_a : c_a + 2048] = F.log_softmax(logits_full.index_select(0, u_sl).float(), dim=-1)
                    del logits_full
                else:
                    lm_scored = F.log_softmax((h_w.index_select(0, q_scored) @ W_dt.t()).float(), dim=-1)
                    out_sub = torch.empty((int(union_ix.numel()), V), dtype=torch.float32, device=device)
                    for c_a in range(0, int(union_ix.numel()), 2048):
                        u_sl = union_ix[c_a : c_a + 2048]
                        out_sub[c_a : c_a + 2048] = F.log_softmax((h_w.index_select(0, u_sl) @ W_dt.t()).float(), dim=-1)

                base_nll = -lm_scored.gather(1, tgt_scored[:, None]).squeeze(-1)
                doc_stats[d_idx, 0] += float(base_nll.double().sum().item()) / LN2

                if tc_ix.numel() > 0:
                    state_w = pointer.prepare(x_dev, h_w, eos_id=eos_id)
                    tc_in_u = torch.searchsorted(union_ix, tc_ix)
                    for chunk_k in range(0, int(tc_ix.numel()), 128):
                        ix_c = tc_ix[chunk_k : chunk_k + 128]
                        u_c = tc_in_u[chunk_k : chunk_k + 128]
                        n_c = int(ix_c.numel())
                        ix_pad = F.pad(ix_c, (0, 128 - n_c), value=int(ix_c[0].item())) if n_c < 128 else ix_c
                        u_pad = F.pad(u_c, (0, 128 - n_c), value=int(u_c[0].item())) if n_c < 128 else u_c
                        lm_c = out_sub.index_select(0, u_pad)
                        ptr_c = pointer(x_dev, h_w, ix_pad, lm_c, state_w)
                        out_sub.index_copy_(0, u_c, F.log_softmax(ptr_c[:n_c], dim=-1))

                sc_in_u = torch.searchsorted(union_ix, q_scored)
                lp_ptr_sc = out_sub.index_select(0, sc_in_u).clamp_min(-45.0)
                ptr_nll = -lp_ptr_sc.gather(1, tgt_scored[:, None]).squeeze(-1)
                doc_stats[d_idx, 1] += float(ptr_nll.double().sum().item()) / LN2

                w_list = x_1d.tolist()
                ppm_tc, _, p_cands, p_scores, p_bytes, p_mass, p_strm = tristream_ppm_scan(
                    x_dev, w_list, vtbl, vtbl_gpu, ctok
                )
                n_sc = int(q_scored.numel())
                sc_cands = torch.full((n_sc, 4), -1, dtype=torch.int32, device=device)
                sc_scores = torch.zeros((n_sc, 4), dtype=torch.float32, device=device)
                sc_bytes = torch.zeros((n_sc, 4), dtype=torch.int32, device=device)
                sc_mass = torch.zeros((n_sc, 4), dtype=torch.float32, device=device)
                sc_strm = torch.zeros((n_sc, 4), dtype=torch.int32, device=device)
                if ppm_tc.numel() > 0:
                    pos_m = torch.searchsorted(ppm_tc, q_scored)
                    pos_cl = pos_m.clamp(max=int(ppm_tc.numel()) - 1)
                    hit_m = (pos_m < int(ppm_tc.numel())) & (ppm_tc.index_select(0, pos_cl) == q_scored)
                    if bool(hit_m.any()):
                        h_rows = torch.nonzero(hit_m, as_tuple=False).squeeze(-1)
                        m_rows = pos_cl.index_select(0, h_rows)
                        sc_cands.index_copy_(0, h_rows, p_cands.index_select(0, m_rows).to(torch.int32))
                        sc_scores.index_copy_(0, h_rows, p_scores.index_select(0, m_rows))
                        sc_bytes.index_copy_(0, h_rows, p_bytes.index_select(0, m_rows).to(torch.int32))
                        sc_mass.index_copy_(0, h_rows, p_mass.index_select(0, m_rows))
                        sc_strm.index_copy_(0, h_rows, p_strm.index_select(0, m_rows).to(torch.int32))

                pmax_sc = torch.exp(lp_ptr_sc.amax(dim=-1))
                c0_cl = sc_cands[:, 0].long().clamp(min=0, max=V - 1)
                lpc0_sc = lp_ptr_sc.gather(1, c0_cl[:, None]).squeeze(-1)
                lpc0_sc = torch.where(sc_cands[:, 0] >= 0, lpc0_sc, torch.full_like(lpc0_sc, -9.2))

                rec_doc.append(np.full(n_sc, d_idx, dtype=np.int32))
                rec_lp_tgt.append((-ptr_nll).cpu().numpy().astype(np.float32))
                rec_pmax.append(pmax_sc.cpu().numpy().astype(np.float32))
                rec_lpc0.append(lpc0_sc.cpu().numpy().astype(np.float32))
                rec_cands.append(sc_cands.cpu().numpy())
                rec_scores.append(sc_scores.cpu().numpy())
                rec_bytes.append(sc_bytes.cpu().numpy())
                rec_mass.append(sc_mass.cpu().numpy())
                rec_stream.append(sc_strm.cpu().numpy())
                rec_tgt.append(tgt_scored_np.astype(np.int32))
    else:
        n_hold = len(holdout_texts)
        if smoke_mode and n_hold > 2:
            n_hold = 2
        L_win = T_cap - (1 if (bos_id is not None and bos_id >= 0) else 0)
        L_win = max(64, L_win)

        # Holdout accumulators: `[base_bits, ptr_bits, arg_bytes]` per doc
        doc_stats = np.zeros((max(1, n_hold), 3), dtype=np.float64)
        # Compact sufficient statistics for `TriStreamPPM` calibration on `<tool_args>` tokens
        rec_doc, rec_lp_tgt, rec_pmax, rec_lpc0 = [], [], [], []
        rec_cands, rec_scores, rec_bytes, rec_mass, rec_stream, rec_tgt = [], [], [], [], [], []

        my_docs = list(range(rank, n_hold, world))
        with torch.no_grad():
            for d_idx in my_docs:
                text = holdout_texts[d_idx]
                if not text:
                    continue
                if hasattr(ctok, "encode") and hasattr(ctok, "token_offsets"):
                    full_ids = ctok.encode(text)
                    offs_char = ctok.token_offsets(text)
                else:
                    enc = ctok.encode(text, add_special_tokens=False)
                    full_ids, offs_char = enc.ids, enc.offsets
                n_tok = len(full_ids)
                if n_tok < 4:
                    continue

                a_spans = assistant_spans_fn(text)
                tc_spans = tool_call_spans_fn(text, a_spans)
                arg_spans = tool_args_spans_fn(text, tc_spans)
                if not arg_spans:
                    continue
                offs_arr = np.asarray(offs_char, dtype=np.int64)
                arg_mask = model_output_mask_fn(text, offs_arr, arg_spans)
                arg_bytes = float(span_bytes_fn(text, arg_spans))
                if arg_bytes <= 0.0 or not arg_mask.any():
                    continue
                doc_stats[d_idx, 2] = arg_bytes

                full_t = torch.as_tensor(full_ids, dtype=torch.long)
                for lo, hi, s_prev, prepend in _sliding_plan(n_tok, L_win, bos_id if bos_id >= 0 else None, int(full_ids[0])):
                    seg = full_t[lo:hi]
                    off_b = 1 if prepend else 0
                    x_1d = torch.cat([torch.tensor([bos_id], dtype=torch.long), seg]) if prepend else seg
                    s_eff = max(s_prev, lo + 1 - off_b)
                    if s_eff >= hi:
                        continue

                    # Check if this window scores any `tool_args` token before running forward!
                    win_arg_mask = arg_mask[s_eff:hi]
                    if not win_arg_mask.any():
                        continue

                    x_dev = x_1d.to(device)
                    W_len = int(x_dev.numel())
                    cu, _, pos_ids, dk = doc_boundaries_fn(x_dev[None], eos_id=eos_id)
                    cos = rope_cos.index_select(0, pos_ids)
                    sin = rope_sin.index_select(0, pos_ids)
                    lp_pos = torch.log1p(pos_ids.to(torch.float32) * (1.0 / 16.0))
                    sl = (~dk) | (x_dev == eot_id) if eot_id >= 0 else (~dk)
                    h_w = model.hidden(x_dev, cos, sin, dk, cu, W_len, log_pos=lp_pos, sink_local=sl)
                    W_dt = W_head.to(h_w.dtype)

                    # Base LM logits only at needed positions + `<tool_call>` positions!
                    tc_ix = call_positions_causal(x_dev, vtbl["tags"], bos_id=bos_id, eos_id=eos_id)
                    rel_scored = np.flatnonzero(win_arg_mask)
                    q_scored_np = (s_eff + rel_scored) - lo + off_b - 1
                    tgt_scored_np = np.asarray(full_ids[s_eff:hi], dtype=np.int64)[rel_scored]
                    q_scored = torch.from_numpy(q_scored_np).to(device=device, dtype=torch.long)
                    tgt_scored = torch.from_numpy(tgt_scored_np).to(device=device, dtype=torch.long)

                    # Base LM bits on `q_scored`
                    lm_scored = F.log_softmax((h_w.index_select(0, q_scored) @ W_dt.t()).float(), dim=-1)
                    base_nll = -lm_scored.gather(1, tgt_scored[:, None]).squeeze(-1)
                    doc_stats[d_idx, 0] += float(base_nll.double().sum().item()) / LN2

                    # Pointer log-probs on union of `tc_ix` and `q_scored`
                    union_ix = torch.unique(torch.cat([tc_ix, q_scored]), sorted=True)
                    out_sub = torch.empty((int(union_ix.numel()), V), dtype=torch.float32, device=device)
                    for c_a in range(0, int(union_ix.numel()), 2048):
                        u_sl = union_ix[c_a : c_a + 2048]
                        out_sub[c_a : c_a + 2048] = F.log_softmax((h_w.index_select(0, u_sl) @ W_dt.t()).float(), dim=-1)

                    if tc_ix.numel() > 0:
                        state_w = pointer.prepare(x_dev, h_w, eos_id=eos_id)
                        tc_in_u = torch.searchsorted(union_ix, tc_ix)
                        for chunk_k in range(0, int(tc_ix.numel()), 128):
                            ix_c = tc_ix[chunk_k : chunk_k + 128]
                            u_c = tc_in_u[chunk_k : chunk_k + 128]
                            n_c = int(ix_c.numel())
                            ix_pad = F.pad(ix_c, (0, 128 - n_c), value=int(ix_c[0].item())) if n_c < 128 else ix_c
                            u_pad = F.pad(u_c, (0, 128 - n_c), value=int(u_c[0].item())) if n_c < 128 else u_c
                            lm_c = out_sub.index_select(0, u_pad)
                            ptr_c = pointer(x_dev, h_w, ix_pad, lm_c, state_w)
                            out_sub.index_copy_(0, u_c, F.log_softmax(ptr_c[:n_c], dim=-1))

                    sc_in_u = torch.searchsorted(union_ix, q_scored)
                    lp_ptr_sc = out_sub.index_select(0, sc_in_u).clamp_min(-45.0)
                    ptr_nll = -lp_ptr_sc.gather(1, tgt_scored[:, None]).squeeze(-1)
                    doc_stats[d_idx, 1] += float(ptr_nll.double().sum().item()) / LN2

                    # `TriStreamPPM` candidates aligned to `q_scored`
                    w_list = x_1d.tolist()
                    ppm_tc, _, p_cands, p_scores, p_bytes, p_mass, p_strm = tristream_ppm_scan(
                        x_dev, w_list, vtbl, vtbl_gpu, ctok
                    )
                    n_sc = int(q_scored.numel())
                    sc_cands = torch.full((n_sc, 4), -1, dtype=torch.int32, device=device)
                    sc_scores = torch.zeros((n_sc, 4), dtype=torch.float32, device=device)
                    sc_bytes = torch.zeros((n_sc, 4), dtype=torch.int32, device=device)
                    sc_mass = torch.zeros((n_sc, 4), dtype=torch.float32, device=device)
                    sc_strm = torch.zeros((n_sc, 4), dtype=torch.int32, device=device)
                    if ppm_tc.numel() > 0:
                        pos_m = torch.searchsorted(ppm_tc, q_scored)
                        pos_cl = pos_m.clamp(max=int(ppm_tc.numel()) - 1)
                        hit_m = (pos_m < int(ppm_tc.numel())) & (ppm_tc.index_select(0, pos_cl) == q_scored)
                        if bool(hit_m.any()):
                            h_rows = torch.nonzero(hit_m, as_tuple=False).squeeze(-1)
                            m_rows = pos_cl.index_select(0, h_rows)
                            sc_cands.index_copy_(0, h_rows, p_cands.index_select(0, m_rows).to(torch.int32))
                            sc_scores.index_copy_(0, h_rows, p_scores.index_select(0, m_rows))
                            sc_bytes.index_copy_(0, h_rows, p_bytes.index_select(0, m_rows).to(torch.int32))
                            sc_mass.index_copy_(0, h_rows, p_mass.index_select(0, m_rows))
                            sc_strm.index_copy_(0, h_rows, p_strm.index_select(0, m_rows).to(torch.int32))

                    pmax_sc = torch.exp(lp_ptr_sc.amax(dim=-1))
                    c0_cl = sc_cands[:, 0].long().clamp(min=0, max=V - 1)
                    lpc0_sc = lp_ptr_sc.gather(1, c0_cl[:, None]).squeeze(-1)
                    lpc0_sc = torch.where(sc_cands[:, 0] >= 0, lpc0_sc, torch.full_like(lpc0_sc, -9.2))

                    rec_doc.append(np.full(n_sc, d_idx, dtype=np.int32))
                    rec_lp_tgt.append((-ptr_nll).cpu().numpy().astype(np.float32))
                    rec_pmax.append(pmax_sc.cpu().numpy().astype(np.float32))
                    rec_lpc0.append(lpc0_sc.cpu().numpy().astype(np.float32))
                    rec_cands.append(sc_cands.cpu().numpy())
                    rec_scores.append(sc_scores.cpu().numpy())
                    rec_bytes.append(sc_bytes.cpu().numpy())
                    rec_mass.append(sc_mass.cpu().numpy())
                    rec_stream.append(sc_strm.cpu().numpy())
                    rec_tgt.append(tgt_scored_np.astype(np.int32))

    # Gather holdout stats across ranks
    doc_stats_t = torch.from_numpy(doc_stats).to(device=device, dtype=torch.float64)
    if use_ddp and world > 1:
        dist.all_reduce(doc_stats_t, op=dist.ReduceOp.SUM)
    doc_stats_all = doc_stats_t.cpu().numpy()

    tot_bytes = float(doc_stats_all[:, 2].sum())
    base_bpb = float(doc_stats_all[:, 0].sum() / max(1.0, tot_bytes)) if tot_bytes > 0 else 0.0
    ptr_bpb = float(doc_stats_all[:, 1].sum() / max(1.0, tot_bytes)) if tot_bytes > 0 else 0.0
    use_pointer = (tot_bytes > 0.0 and ptr_bpb < base_bpb - 1e-4) or smoke_mode

    # Gather compact per-token records for `TriStreamPPM` gate optimization on rank 0, then broadcast `tristream_cfg`
    local_pack = {
        "doc": np.concatenate(rec_doc) if rec_doc else np.empty((0,), dtype=np.int32),
        "lp_tgt": np.concatenate(rec_lp_tgt) if rec_lp_tgt else np.empty((0,), dtype=np.float32),
        "pmax": np.concatenate(rec_pmax) if rec_pmax else np.empty((0,), dtype=np.float32),
        "lpc0": np.concatenate(rec_lpc0) if rec_lpc0 else np.empty((0,), dtype=np.float32),
        "cands": np.concatenate(rec_cands) if rec_cands else np.empty((0, 4), dtype=np.int32),
        "scores": np.concatenate(rec_scores) if rec_scores else np.empty((0, 4), dtype=np.float32),
        "bytes": np.concatenate(rec_bytes) if rec_bytes else np.empty((0, 4), dtype=np.int32),
        "mass": np.concatenate(rec_mass) if rec_mass else np.empty((0, 4), dtype=np.float32),
        "stream": np.concatenate(rec_stream) if rec_stream else np.empty((0, 4), dtype=np.int32),
        "tgt": np.concatenate(rec_tgt) if rec_tgt else np.empty((0,), dtype=np.int32),
    }
    if use_ddp and world > 1:
        gathered = [None] * world
        dist.all_gather_object(gathered, local_pack)
    else:
        gathered = [local_pack]

    tristream_cfg = {"enabled": False, "params": list(DEFAULT_TRISTREAM_PARAMS)}
    val_ptr_bpb = ptr_bpb
    val_stack_bpb = ptr_bpb

    if rank == 0 and use_pointer:
        all_doc = np.concatenate([g["doc"] for g in gathered])
        if len(all_doc) >= 64 and n_hold >= 2:
            split_d = max(1, n_hold // 2)
            fit_m = torch.from_numpy(all_doc < split_d).to(device=device)
            val_m = torch.from_numpy(all_doc >= split_d).to(device=device)
            fit_bytes = float(doc_stats_all[:split_d, 2].sum())
            val_bytes = float(doc_stats_all[split_d:, 2].sum())

            if fit_bytes > 0 and val_bytes > 0 and bool(fit_m.any()) and bool(val_m.any()):
                lp_tgt_t = torch.from_numpy(np.concatenate([g["lp_tgt"] for g in gathered])).to(device=device)
                pmax_t = torch.from_numpy(np.concatenate([g["pmax"] for g in gathered])).to(device=device)
                lpc0_t = torch.from_numpy(np.concatenate([g["lpc0"] for g in gathered])).to(device=device)
                cands_t = torch.from_numpy(np.concatenate([g["cands"] for g in gathered])).to(device=device, dtype=torch.long)
                scores_t = torch.from_numpy(np.concatenate([g["scores"] for g in gathered])).to(device=device)
                bytes_t = torch.from_numpy(np.concatenate([g["bytes"] for g in gathered])).to(device=device, dtype=torch.long)
                mass_t = torch.from_numpy(np.concatenate([g["mass"] for g in gathered])).to(device=device)
                strm_t = torch.from_numpy(np.concatenate([g["stream"] for g in gathered])).to(device=device, dtype=torch.long)
                tgt_t = torch.from_numpy(np.concatenate([g["tgt"] for g in gathered])).to(device=device, dtype=torch.long)

                init_th = torch.tensor(DEFAULT_TRISTREAM_PARAMS, dtype=torch.float32, device=device)
                theta_p = nn.Parameter(init_th.clone())

                def _eval_bits(th: torch.Tensor, mask_b: torch.Tensor, byte_denom: float) -> torch.Tensor:
                    log_pi, p_cp, has_cp = compute_tristream_residual_gate(
                        pmax_t[mask_b], lpc0_t[mask_b], cands_t[mask_b], scores_t[mask_b],
                        bytes_t[mask_b], mass_t[mask_b], strm_t[mask_b], th,
                    )
                    lp_b = lp_tgt_t[mask_b] + log_pi[:, 0]
                    hit_k = (cands_t[mask_b] == tgt_t[mask_b, None]) & has_cp[:, None]
                    p_hit = (p_cp * hit_k.to(torch.float32)).sum(dim=-1)
                    has_h = p_hit > 1e-8
                    lp_tot = torch.where(
                        has_h,
                        torch.logaddexp(lp_b, log_pi[:, 1] + torch.log(p_hit.clamp_min(1e-30))),
                        lp_b,
                    )
                    return (-lp_tot.sum()) / (LN2 * byte_denom)

                with torch.no_grad():
                    val_ptr_bpb = float(((-lp_tgt_t[val_m].double().sum()) / (LN2 * val_bytes)).item())
                    best_val = float(_eval_bits(init_th, val_m, val_bytes).item())
                    best_th = init_th.detach().clone()

                opt_th = torch.optim.Adam([theta_p], lr=0.03)
                n_th_steps = 20 if smoke_mode else 200
                for s_th in range(n_th_steps):
                    opt_th.zero_grad(set_to_none=True)
                    loss_fit = _eval_bits(theta_p, fit_m, fit_bytes) + 1e-4 * (theta_p - init_th).square().sum()
                    loss_fit.backward()
                    opt_th.step()
                    if (s_th + 1) % 20 == 0:
                        with torch.no_grad():
                            cur_v = float(_eval_bits(theta_p, val_m, val_bytes).item())
                            if cur_v < best_val:
                                best_val = cur_v
                                best_th = theta_p.detach().clone()

                val_stack_bpb = best_val
                if best_val < val_ptr_bpb - 1e-4:
                    tristream_cfg = {
                        "enabled": True,
                        "params": [round(float(x), 6) for x in best_th.cpu().tolist()],
                    }

    if use_ddp and world > 1:
        obj_list = [(bool(use_pointer), tristream_cfg, float(val_ptr_bpb), float(val_stack_bpb))]
        dist.broadcast_object_list(obj_list, src=0)
        use_pointer, tristream_cfg, val_ptr_bpb, val_stack_bpb = obj_list[0]

    info = {
        "ptr_enabled": bool(use_pointer),
        "tristream_enabled": bool(tristream_cfg.get("enabled", False)),
        "holdout_base_bpb": round(base_bpb, 5),
        "holdout_ptr_bpb": round(ptr_bpb, 5),
        "ptr_gain_bpb": round(base_bpb - ptr_bpb, 5),
        "val_ptr_bpb": round(val_ptr_bpb, 5),
        "val_stack_bpb": round(val_stack_bpb, 5),
        "tristream_val_gain_bpb": round(val_ptr_bpb - val_stack_bpb, 5),
        "ptr_fit_s": round(t_ptr_done - t0, 2),
        "total_s": round(time.perf_counter() - t0, 2),
    }
    return (pointer if use_pointer else None), tristream_cfg, info
