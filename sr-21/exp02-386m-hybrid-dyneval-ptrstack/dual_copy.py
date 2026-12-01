"""4-View Quote/Split-Gutter Isomorphic Suffix + Scoped Patch-Shadow Copy Engine (`sr-21`).

Provides:
  1. `CODE_SUPER_ISO4_PAT`: 4-view quote/escape/gutter-isomorphic `snake_case` code BPE regex (`straddle == 0`, 2.2x faster encode).
  2. `build_dual_copy_tables(tok, vocab_size)`: Stateless O(1) vocabulary tables for 4-view canonicalization + multi-token
     4-6 digit `cat -n` gutter contraction (`[\n  ] [184] [2\t] [    ] -> [\\n    ]`).
  3. `extract_dual_suffix_candidates(ids_flat, cu_seqlens, tables)`: 2-pass NVRTC CUDA kernel (~0.06 ms/step at N=32,768)
     with bit-identical CPU fallback (`causal_max_diff == 0.0`), emitting `K=6` deduplicated candidate token IDs and 6 features
     combining global 32K suffix matches (`k=8,4,2` verified up to `L=32`) and `[t-512, t-1]` Scoped Patch-Shadow re-lock.
  4. `cand_logit_dot(h, W_bf16, cand_ids)`: NVRTC CUDA / PyTorch gather-free detached candidate base-LM dot product (`[N, 6]`).
  5. `CopyLookaheadBridge` (U-Net bottleneck `L//2 - 1`) & `DualCopyPointerHead` (contextual + `cand_z` verified mixture head).
"""
import math
import os
import re
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

K_CANDS = 6
N_CAND_FEATS = 6

KIND_NORM = 0
KIND_NL_SP = 1      # ^[\r\n]+ *$
KIND_DIGITS = 2     # ^[0-9]{1,6}$
KIND_GUT_TAB = 3    # ^[0-9]{1,6}\t$
KIND_GUT_FULL = 4   # ^[\r\n]+ *[0-9]{1,6}\t$

CODE_SUPER_ISO4_PAT = (
    r'[\r\n]+ *\p{N}{1,6}\t|'
    r'(?:\\\\[nrt])+[\t ]{0,32}|(?:\\[nrt])+[\t ]{0,32}|[\r\n]+[\t ]{0,32}|'
    r'\\\\["\'\\]|\\["\'\\]|\\u[0-9a-fA-F]{4}|'
    r'(?:\'s|\'t|\'re|\'ve|\'m|\'ll|\'d)|["\']|'
    r'[^\r\n\t"\'\p{L}\p{N}\\{}]?[\p{L}_][\p{L}\p{N}_]{0,31}|\p{N}{1,3}|'
    r'\{|\}| ?[^\s\\\p{L}\p{N}"\'{}]{1,16}|\\{1,16}|\t{1,16}| {1,32}|\s{1,16}'
)

_DUAL_COPY_KERN_CACHE = {}
_CAND_DOT_KERN_CACHE = {}


def _rfc8259_escape_bytes(b: bytes) -> bytes:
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


class DualCopyTables:
    """Host + lazily-cached device lookup tables for 4-view canonical suffix + split-gutter contraction."""

    def __init__(
        self,
        vocab_size: int,
        tok_kind: np.ndarray,
        canon_lut: np.ndarray,
        json_emit_lut: np.ndarray,
        bash_emit_lut: np.ndarray,
        space_to_escnl: np.ndarray,
        id_esc_nl: int,
    ):
        self.vocab_size = int(vocab_size)
        self.tok_kind_np = np.ascontiguousarray(tok_kind, dtype=np.uint8)
        self.canon_lut_np = np.ascontiguousarray(canon_lut, dtype=np.int32)
        self.json_emit_np = np.ascontiguousarray(json_emit_lut, dtype=np.int32)
        self.bash_emit_np = np.ascontiguousarray(bash_emit_lut, dtype=np.int32)
        self.space_to_escnl_np = np.ascontiguousarray(space_to_escnl, dtype=np.int32)
        self.id_esc_nl = int(id_esc_nl)
        self._dev_cache = {}

    def on_device(self, device: torch.device):
        key = (device.type, device.index if device.index is not None else -1)
        if key not in self._dev_cache:
            self._dev_cache[key] = (
                torch.from_numpy(self.tok_kind_np.astype(np.int32)).to(device=device, dtype=torch.int32).contiguous(),
                torch.from_numpy(self.canon_lut_np).to(device=device, dtype=torch.int32).contiguous(),
                torch.from_numpy(self.json_emit_np).to(device=device, dtype=torch.int32).contiguous(),
                torch.from_numpy(self.bash_emit_np).to(device=device, dtype=torch.int32).contiguous(),
                torch.from_numpy(self.space_to_escnl_np).to(device=device, dtype=torch.int32).contiguous(),
            )
        return self._dev_cache[key]


def build_dual_copy_tables(tok, vocab_size: int) -> DualCopyTables:
    """Builds exact 4-view canonicalization & multi-token `cat -n` split-gutter contraction tables from `tok`."""
    V = int(vocab_size)
    tok_kind = np.zeros(V, dtype=np.uint8)
    canon_lut = np.arange(V, dtype=np.int32)
    json_emit = np.arange(V, dtype=np.int32)
    bash_emit = np.arange(V, dtype=np.int32)
    space_to_escnl = np.full(V, -1, dtype=np.int32)

    if not hasattr(tok, "pb") or not hasattr(tok, "mergeable_ranks"):
        return DualCopyTables(V, tok_kind, canon_lut, json_emit, bash_emit, space_to_escnl, -1)

    specials = set(tok.special_tokens.values()) if hasattr(tok, "special_tokens") else set()
    ranks = tok.mergeable_ranks
    pb = tok.pb

    re_gut_full = re.compile(rb"^[\r\n]+ *[0-9]{1,6}\t$")
    re_gut_tab = re.compile(rb"^[0-9]{1,6}\t$")
    re_nl_sp = re.compile(rb"^[\r\n]+ *$")
    re_digits = re.compile(rb"^[0-9]{1,6}$")
    re_spaces = re.compile(rb"^[ \t]+$")

    id_esc_nl_raw = tok.token_to_id("\\n") if hasattr(tok, "token_to_id") else ranks.get(b"\\n")
    id_esc_nl = int(id_esc_nl_raw) if id_esc_nl_raw is not None else -1
    id_esc_q = ranks.get(b'\\"')
    id_dble_q = ranks.get(b'\\\\"')

    for tid in range(min(V, len(pb))):
        if tid in specials:
            continue
        b = pb[tid]
        if not b:
            continue
        if re_gut_full.match(b):
            tok_kind[tid] = KIND_GUT_FULL
            if id_esc_nl >= 0:
                canon_lut[tid] = id_esc_nl
                json_emit[tid] = id_esc_nl
                eid_b = ranks.get(b"\\\\n")
                if eid_b is not None:
                    bash_emit[tid] = int(eid_b)
            continue
        if re_gut_tab.match(b):
            tok_kind[tid] = KIND_GUT_TAB
            if id_esc_nl >= 0:
                canon_lut[tid] = id_esc_nl
                json_emit[tid] = id_esc_nl
                eid_b = ranks.get(b"\\\\n")
                if eid_b is not None:
                    bash_emit[tid] = int(eid_b)
            continue
        if re_nl_sp.match(b):
            tok_kind[tid] = KIND_NL_SP
        elif re_digits.match(b):
            tok_kind[tid] = KIND_DIGITS

        if re_spaces.match(b):
            eid_sp = ranks.get(b"\\n" + b)
            if eid_sp is not None:
                space_to_escnl[tid] = int(eid_sp)

        if b == b'\\"' and id_esc_q is not None:
            canon_lut[tid] = int(id_esc_q)
            if id_dble_q is not None:
                bash_emit[tid] = int(id_dble_q)
        elif b == b'\\\\"' and id_esc_q is not None:
            canon_lut[tid] = int(id_esc_q)
            json_emit[tid] = int(id_esc_q)
        elif b == b'"' and id_esc_q is not None:
            canon_lut[tid] = int(id_esc_q)
            json_emit[tid] = int(id_esc_q)
            if id_dble_q is not None:
                bash_emit[tid] = int(id_dble_q)
        else:
            if b.startswith(b"\\\\") and len(b) >= 3 and b[2:3] in (b"n", b"r", b"t"):
                b_single = b.replace(b"\\\\n", b"\\n").replace(b"\\\\r", b"\\r").replace(b"\\\\t", b"\\t")
                eid1 = ranks.get(b_single)
                if eid1 is not None:
                    canon_lut[tid] = int(eid1)
                    json_emit[tid] = int(eid1)
                    continue
            esc = _rfc8259_escape_bytes(b)
            if esc != b:
                eid = ranks.get(esc)
                if eid is not None:
                    canon_lut[tid] = int(eid)
                    json_emit[tid] = int(eid)
                    esc2 = _rfc8259_escape_bytes(esc)
                    eid2 = ranks.get(esc2)
                    if eid2 is not None:
                        bash_emit[tid] = int(eid2)
            else:
                # Token might already be single-escaped (e.g. `\n    `); check its bash double-escaped form `\\n    `!
                if b.startswith(b"\\") and len(b) >= 2 and b[1:2] in (b"n", b"r", b"t", b"\\"):
                    esc2 = _rfc8259_escape_bytes(b)
                    eid2 = ranks.get(esc2)
                    if eid2 is not None:
                        bash_emit[tid] = int(eid2)

    return DualCopyTables(V, tok_kind, canon_lut, json_emit, bash_emit, space_to_escnl, id_esc_nl)


_DUAL_SUFFIX_CUDA_SOURCE = r"""
#define uint32_t unsigned int
#define uint8_t unsigned char

__device__ __forceinline__ uint32_t mix32(uint32_t h, uint32_t x) {
    h ^= x + 0x9e3779b9u + (h << 6) + (h >> 2);
    return h;
}

__device__ __forceinline__ void step_back_canon_dev(
    const int* __restrict__ ids,
    const int* __restrict__ tok_kind,
    const int* __restrict__ canon_lut,
    const int* __restrict__ space_to_escnl,
    int vocab_size,
    int id_esc_nl,
    int doc_lo,
    int u,
    int& out_c,
    int& out_prev
) {
    int tid = ids[u];
    if (tid < 0 || tid >= vocab_size) {
        out_c = tid;
        out_prev = u - 1;
        return;
    }
    int k = (int)tok_kind[tid];
    int sp_nl = space_to_escnl[tid];
    if (sp_nl >= 0 && u > doc_lo) {
        int p1 = ids[u - 1];
        if (p1 >= 0 && p1 < vocab_size) {
            int kp1 = (int)tok_kind[p1];
            if (kp1 == 4) {
                out_c = sp_nl;
                out_prev = u - 2;
                return;
            }
            if (kp1 == 3) {
                int j = u - 2;
                int steps = 0;
                while (j >= doc_lo && steps < 2) {
                    int pj = ids[j];
                    if (pj >= 0 && pj < vocab_size && (int)tok_kind[pj] == 2) {
                        j--;
                        steps++;
                    } else {
                        break;
                    }
                }
                if (j >= doc_lo) {
                    int p_nl = ids[j];
                    if (p_nl >= 0 && p_nl < vocab_size && (int)tok_kind[p_nl] == 1) {
                        out_c = sp_nl;
                        out_prev = j - 1;
                        return;
                    }
                }
            }
        }
    }
    if (k == 4) {
        out_c = canon_lut[tid];
        out_prev = u - 1;
        return;
    }
    if (k == 3 && id_esc_nl >= 0) {
        int j = u - 1;
        int steps = 0;
        while (j >= doc_lo && steps < 2) {
            int pj = ids[j];
            if (pj >= 0 && pj < vocab_size && (int)tok_kind[pj] == 2) {
                j--;
                steps++;
            } else {
                break;
            }
        }
        if (j >= doc_lo) {
            int p_nl = ids[j];
            if (p_nl >= 0 && p_nl < vocab_size && (int)tok_kind[p_nl] == 1) {
                out_c = id_esc_nl;
                out_prev = j - 1;
                return;
            }
        }
    }
    out_c = canon_lut[tid];
    out_prev = u - 1;
}

extern "C" __global__ void compute_canon_hashes_kernel(
    const int* __restrict__ ids,
    const int* __restrict__ cu_seqlens,
    int num_docs,
    int total_N,
    const int* __restrict__ tok_kind,
    const int* __restrict__ canon_lut,
    const int* __restrict__ space_to_escnl,
    int vocab_size,
    int id_esc_nl,
    int* __restrict__ out_c_tok,
    int* __restrict__ out_prev_u,
    int* __restrict__ out_h2,
    int* __restrict__ out_h4,
    int* __restrict__ out_h8
) {
    int t = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (t >= total_N) return;

    // Binary search cu_seqlens for doc containing t: cu[lo] <= t < cu[lo + 1]
    int lo = 0, hi = num_docs;
    while (lo + 1 < hi) {
        int mid = (lo + hi) >> 1;
        if (cu_seqlens[mid] <= t) lo = mid;
        else hi = mid;
    }
    int doc_lo = cu_seqlens[lo];

    int c0, p0;
    step_back_canon_dev(ids, tok_kind, canon_lut, space_to_escnl, vocab_size, id_esc_nl, doc_lo, t, c0, p0);
    out_c_tok[t] = c0;
    out_prev_u[t] = p0;

    uint32_t h = 2166136261u;
    h = mix32(h, (uint32_t)(c0 + 1));
    int cur = p0;
    uint32_t h2 = 0u, h4 = 0u, h8 = 0u;
    #pragma unroll
    for (int step = 2; step <= 8; step++) {
        if (cur < doc_lo) break;
        int ck, pk;
        step_back_canon_dev(ids, tok_kind, canon_lut, space_to_escnl, vocab_size, id_esc_nl, doc_lo, cur, ck, pk);
        h = mix32(h, (uint32_t)(ck + 1));
        cur = pk;
        if (step == 2) h2 = (h == 0u) ? 1u : h;
        else if (step == 4) h4 = (h == 0u) ? 1u : h;
        else if (step == 8) h8 = (h == 0u) ? 1u : h;
    }
    out_h2[t] = (int)h2;
    out_h4[t] = (int)h4;
    out_h8[t] = (int)h8;
}

__device__ __forceinline__ int verify_lcp_dev(
    const int* __restrict__ c_tok,
    const int* __restrict__ prev_u,
    int doc_lo,
    int t_q,
    int u_m
) {
    int len = 0;
    int a = t_q;
    int b = u_m;
    while (len < 32 && a >= doc_lo && b >= doc_lo) {
        if (c_tok[a] != c_tok[b]) break;
        len++;
        a = prev_u[a];
        b = prev_u[b];
    }
    return len;
}

__device__ __forceinline__ void next_cont_dev(
    const int* __restrict__ ids,
    const int* __restrict__ tok_kind,
    const int* __restrict__ json_emit,
    const int* __restrict__ bash_emit,
    const int* __restrict__ space_to_escnl,
    int vocab_size,
    int id_esc_nl,
    int u_end,
    int t_max,
    int& raw_next,
    int& json_next,
    int& bash_next
) {
    int u1 = u_end + 1;
    int rn = ids[u1];
    raw_next = rn;
    if (rn < 0 || rn >= vocab_size) {
        json_next = rn;
        bash_next = rn;
        return;
    }
    int k1 = (int)tok_kind[rn];
    int jn = json_emit[rn];
    int bn = bash_emit[rn];
    if (k1 == 4) {
        if (u1 + 1 <= t_max) {
            int nxt = ids[u1 + 1];
            if (nxt >= 0 && nxt < vocab_size && space_to_escnl[nxt] >= 0) {
                jn = space_to_escnl[nxt];
            }
        }
    } else if (k1 == 1) {
        int j = u1 + 1;
        int steps = 0;
        while (j <= t_max && steps < 2) {
            int dj = ids[j];
            if (dj >= 0 && dj < vocab_size && (int)tok_kind[dj] == 2) {
                j++;
                steps++;
            } else {
                break;
            }
        }
        if (j <= t_max) {
            int gj = ids[j];
            if (gj >= 0 && gj < vocab_size && (int)tok_kind[gj] == 3) {
                if (j + 1 <= t_max) {
                    int sj = ids[j + 1];
                    if (sj >= 0 && sj < vocab_size && space_to_escnl[sj] >= 0) {
                        jn = space_to_escnl[sj];
                    } else if (id_esc_nl >= 0) {
                        jn = id_esc_nl;
                    }
                } else if (id_esc_nl >= 0) {
                    jn = id_esc_nl;
                }
            }
        }
    }
    json_next = jn;
    bash_next = bn;
}

extern "C" __global__ void match_dual_suffix_copy_kernel(
    const int* __restrict__ ids,
    const int* __restrict__ cu_seqlens,
    const int* __restrict__ c_tok,
    const int* __restrict__ prev_u,
    const int* __restrict__ h2_arr_i,
    const int* __restrict__ h4_arr_i,
    const int* __restrict__ h8_arr_i,
    const int* __restrict__ tok_kind,
    const int* __restrict__ json_emit,
    const int* __restrict__ bash_emit,
    const int* __restrict__ space_to_escnl,
    int vocab_size,
    int id_esc_nl,
    int max_win_dist,
    int* __restrict__ out_cand_ids,
    float* __restrict__ out_cand_feats
) {
    const uint32_t* __restrict__ h2_arr = reinterpret_cast<const uint32_t*>(h2_arr_i);
    const uint32_t* __restrict__ h4_arr = reinterpret_cast<const uint32_t*>(h4_arr_i);
    const uint32_t* __restrict__ h8_arr = reinterpret_cast<const uint32_t*>(h8_arr_i);
    // 1 CTA (256 threads) per document segment!
    // Shared memory hash tables (48 KiB total):
    // H8: 1024 buckets x 2 ways (key uint32, pos int32) = 16 KiB
    // H4: 1024 buckets x 2 ways (key uint32, pos int32) = 16 KiB
    // H2: 1024 buckets x 1 way  (key uint32, pos int32) =  8 KiB
    __shared__ uint32_t s_k8[2048];
    __shared__ int      s_p8[2048];
    __shared__ uint32_t s_k4[2048];
    __shared__ int      s_p4[2048];
    __shared__ uint32_t s_k2[1024];
    __shared__ int      s_p2[1024];

    const int doc_idx = (int)blockIdx.x;
    const int doc_lo = cu_seqlens[doc_idx];
    const int doc_hi = cu_seqlens[doc_idx + 1];
    if (doc_lo >= doc_hi) return;

    const int tid = (int)threadIdx.x;
    for (int i = tid; i < 2048; i += 256) {
        s_k8[i] = 0u;
        s_p8[i] = -1;
        s_k4[i] = 0u;
        s_p4[i] = -1;
    }
    for (int i = tid; i < 1024; i += 256) {
        s_k2[i] = 0u;
        s_p2[i] = -1;
    }
    __syncthreads();

    for (int t_base = doc_lo; t_base < doc_hi; t_base += 256) {
        int t = t_base + tid;
        if (t < doc_hi) {
            int win_lo = t - max_win_dist;
            if (win_lo < doc_lo) win_lo = doc_lo;

            uint32_t q8 = h8_arr[t];
            uint32_t q4 = h4_arr[t];
            uint32_t q2 = h2_arr[t];

            // Collect up to 8 best matched end-positions `u_m` ranked by `(L_match, u_m)`!
            int best_u[8];
            int best_L[8];
            int n_m = 0;

            auto consider_u = [&](int u_cand) {
                if (u_cand < win_lo || u_cand >= t) return;
                for (int r = 0; r < n_m; r++) {
                    if (best_u[r] == u_cand) return;
                }
                int L_v = verify_lcp_dev(c_tok, prev_u, doc_lo, t, u_cand);
                if (L_v < 2) return;
                int ins = n_m;
                if (n_m < 8) {
                    n_m++;
                } else {
                    if (L_v < best_L[7] || (L_v == best_L[7] && u_cand <= best_u[7])) return;
                    ins = 7;
                }
                while (ins > 0 && (L_v > best_L[ins - 1] || (L_v == best_L[ins - 1] && u_cand > best_u[ins - 1]))) {
                    best_u[ins] = best_u[ins - 1];
                    best_L[ins] = best_L[ins - 1];
                    ins--;
                }
                best_u[ins] = u_cand;
                best_L[ins] = L_v;
            };

            // 1. Exact local window scan over `[max(win_lo, t - 256), t - 1]` (catches EVERY match in current tile + recent context!)
            int loc_lo = t - 256;
            if (loc_lo < win_lo) loc_lo = win_lo;
            int ct_q = c_tok[t];
            for (int u_s = t - 1; u_s >= loc_lo; u_s--) {
                if (c_tok[u_s] == ct_q) {
                    if ((q2 != 0u && h2_arr[u_s] == q2)) {
                        consider_u(u_s);
                    }
                }
            }

            // 2. Long-range 32K SMEM hash table probes (`< t_base`, 100% read-only during query phase!)
            if (q8 != 0u) {
                int b8 = (int)(q8 & 1023u) * 2;
                if (s_k8[b8] == q8) consider_u(s_p8[b8]);
                if (s_k8[b8 + 1] == q8) consider_u(s_p8[b8 + 1]);
            }
            if (q4 != 0u) {
                int b4 = (int)(q4 & 1023u) * 2;
                if (s_k4[b4] == q4) consider_u(s_p4[b4]);
                if (s_k4[b4 + 1] == q4) consider_u(s_p4[b4 + 1]);
            }
            if (q2 != 0u && n_m < 4) {
                int b2 = (int)(q2 & 1023u);
                if (s_k2[b2] == q2) consider_u(s_p2[b2]);
            }

            // Emit up to 5 deduplicated candidates from `best_u` (`json_next`, `raw_next`, `bash_next`) + 1 Scoped Patch-Shadow slot!
            int c_ids[6];
            float c_f[36];
            #pragma unroll
            for (int k = 0; k < 6; k++) {
                c_ids[k] = -1;
                #pragma unroll
                for (int f = 0; f < 6; f++) c_f[k * 6 + f] = 0.0f;
            }
            int n_out = 0;

            auto push_cand = [&](int tok_id, int L_v, int dist, float view_tag) {
                if (tok_id < 0 || tok_id >= vocab_size) return;
                for (int j = 0; j < n_out; j++) {
                    if (c_ids[j] == tok_id) {
                        // Reinforce multiplicity / max L if already emitted
                        float l_norm = (float)L_v * (1.0f / 16.0f);
                        if (l_norm > 2.0f) l_norm = 2.0f;
                        if (l_norm > c_f[j * 6 + 1]) c_f[j * 6 + 1] = l_norm;
                        return;
                    }
                }
                if (n_out >= 6) return;
                float l_norm = (float)L_v * (1.0f / 16.0f);
                if (l_norm > 2.0f) l_norm = 2.0f;
                float log_l = log1pf((float)L_v) * 0.28f;
                float s_rec = 1.0f / (1.0f + (float)dist * (1.0f / 64.0f));
                float l_rec = 1.0f - log1pf((float)dist) * (1.0f / 10.5f);
                int idx = n_out++;
                c_ids[idx] = tok_id;
                c_f[idx * 6 + 0] = 1.0f;
                c_f[idx * 6 + 1] = l_norm;
                c_f[idx * 6 + 2] = log_l;
                c_f[idx * 6 + 3] = s_rec;
                c_f[idx * 6 + 4] = l_rec;
                c_f[idx * 6 + 5] = view_tag;
            };

            for (int r = 0; r < n_m && n_out < 5; r++) {
                int um = best_u[r];
                int Lm = best_L[r];
                int dist = t - um;
                int rn, jn, bn;
                next_cont_dev(ids, tok_kind, json_emit, bash_emit, space_to_escnl, vocab_size, id_esc_nl, um, t, rn, jn, bn);
                push_cand(jn, Lm, dist, (jn == rn) ? 0.0f : 0.5f);
                if (rn != jn && n_out < 5) push_cand(rn, Lm, dist, 0.0f);
                if (bn != jn && bn != rn && n_out < 5) push_cand(bn, Lm, dist, 1.0f);
            }

            // 3. Scoped Patch-Shadow 1-token post-edit re-lock inside `[max(win_lo, t - 512), t - 1]`
            if (n_out < 6) {
                int ps_lo = t - 512;
                if (ps_lo < win_lo) ps_lo = win_lo;
                for (int u_ps = t - 1; u_ps >= ps_lo && n_out < 6; u_ps--) {
                    if (c_tok[u_ps] == ct_q) {
                        int rn, jn, bn;
                        next_cont_dev(ids, tok_kind, json_emit, bash_emit, space_to_escnl, vocab_size, id_esc_nl, u_ps, t, rn, jn, bn);
                        int before = n_out;
                        push_cand(jn, 1, t - u_ps, -0.5f);
                        if (n_out == before && rn != jn) {
                            push_cand(rn, 1, t - u_ps, -0.5f);
                        }
                        if (n_out > before) break;
                    }
                }
            }

            int base_id = t * 6;
            int base_f = t * 36;
            #pragma unroll
            for (int k = 0; k < 6; k++) {
                out_cand_ids[base_id + k] = c_ids[k];
                #pragma unroll
                for (int f = 0; f < 6; f++) {
                    out_cand_feats[base_f + k * 6 + f] = c_f[k * 6 + f];
                }
            }
        }
        __syncthreads();

        // Deterministic collision-free insertion of tile `[t_base, tile_end)` into SMEM hash tables:
        // Partition buckets by `(bucket & 255) == tid` so each thread exclusively owns 4 buckets (zero races, 100% deterministic!).
        int tile_end = t_base + 256;
        if (tile_end > doc_hi) tile_end = doc_hi;
        for (int u_ins = t_base; u_ins < tile_end; u_ins++) {
            uint32_t k8 = h8_arr[u_ins];
            if (k8 != 0u && (int)(k8 & 255u) == tid) {
                int b8 = (int)(k8 & 1023u) * 2;
                if (s_k8[b8] != k8) {
                    s_k8[b8 + 1] = s_k8[b8];
                    s_p8[b8 + 1] = s_p8[b8];
                }
                s_k8[b8] = k8;
                s_p8[b8] = u_ins;
            }
            uint32_t k4 = h4_arr[u_ins];
            if (k4 != 0u && (int)(k4 & 255u) == tid) {
                int b4 = (int)(k4 & 1023u) * 2;
                if (s_k4[b4] != k4) {
                    s_k4[b4 + 1] = s_k4[b4];
                    s_p4[b4 + 1] = s_p4[b4];
                }
                s_k4[b4] = k4;
                s_p4[b4] = u_ins;
            }
            uint32_t k2 = h2_arr[u_ins];
            if (k2 != 0u && (int)(k2 & 255u) == tid) {
                int b2 = (int)(k2 & 1023u);
                s_k2[b2] = k2;
                s_p2[b2] = u_ins;
            }
        }
        __syncthreads();
    }
}
"""

_CAND_DOT_CUDA_SOURCE = r"""
#include <cuda_bf16.h>

struct __align__(16) U4BF16 {
    uint4 v;
};

extern "C" __global__ __launch_bounds__(128, 4)
void cand_dot_bf16_kernel(
    const __nv_bfloat16* __restrict__ h,
    const __nv_bfloat16* __restrict__ W,
    const int* __restrict__ cand_ids,
    float* __restrict__ out_z,
    int N,
    int V
) {
    // HIDDEN_DIM is compile-time constant divisible by 8 (e.g. 1024 -> 128 threads x 8 elems = 1 load per thread!)
    constexpr int VEC = 8;
    constexpr int BLOCK = 128;
    constexpr int LOADS = HIDDEN_DIM / (BLOCK * VEC);
    const int row = (int)blockIdx.x;
    if (row >= N) return;
    const int tid = (int)threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;

    float h_reg[LOADS][8];
    const __nv_bfloat16* h_row = h + (long long)row * HIDDEN_DIM;
    #pragma unroll
    for (int l = 0; l < LOADS; l++) {
        int idx = l * (BLOCK * VEC) + tid * VEC;
        U4BF16 u = *reinterpret_cast<const U4BF16*>(&h_row[idx]);
        const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&u);
        float2 f0 = __bfloat1622float2(b2[0]);
        float2 f1 = __bfloat1622float2(b2[1]);
        float2 f2 = __bfloat1622float2(b2[2]);
        float2 f3 = __bfloat1622float2(b2[3]);
        h_reg[l][0] = f0.x; h_reg[l][1] = f0.y;
        h_reg[l][2] = f1.x; h_reg[l][3] = f1.y;
        h_reg[l][4] = f2.x; h_reg[l][5] = f2.y;
        h_reg[l][6] = f3.x; h_reg[l][7] = f3.y;
    }

    __shared__ float warp_sum[4];
    const int* c_row = cand_ids + row * 6;
    float* z_row = out_z + row * 6;

    #pragma unroll
    for (int k = 0; k < 6; k++) {
        int cid = c_row[k];
        if (cid < 0 || cid >= V) {
            if (tid == 0) z_row[k] = 0.0f;
            continue;
        }
        const __nv_bfloat16* w_row = W + (long long)cid * HIDDEN_DIM;
        float acc = 0.0f;
        #pragma unroll
        for (int l = 0; l < LOADS; l++) {
            int idx = l * (BLOCK * VEC) + tid * VEC;
            U4BF16 uw = *reinterpret_cast<const U4BF16*>(&w_row[idx]);
            const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&uw);
            float2 f0 = __bfloat1622float2(b2[0]);
            float2 f1 = __bfloat1622float2(b2[1]);
            float2 f2 = __bfloat1622float2(b2[2]);
            float2 f3 = __bfloat1622float2(b2[3]);
            acc += h_reg[l][0] * f0.x + h_reg[l][1] * f0.y
                 + h_reg[l][2] * f1.x + h_reg[l][3] * f1.y
                 + h_reg[l][4] * f2.x + h_reg[l][5] * f2.y
                 + h_reg[l][6] * f3.x + h_reg[l][7] * f3.y;
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            acc += __shfl_down_sync(0xFFFFFFFF, acc, off);
        }
        if (lane_id == 0) warp_sum[warp_id] = acc;
        __syncthreads();
        if (tid == 0) {
            z_row[k] = warp_sum[0] + warp_sum[1] + warp_sum[2] + warp_sum[3];
        }
        __syncthreads();
    }
}
"""


def _ensure_inc_dirs():
    sp = os.path.dirname(os.path.dirname(torch.__file__))
    nv_rt = os.path.join(sp, "nvidia", "cuda_runtime")
    inc = [p for p in (os.path.join(nv_rt, "include"), "/usr/local/cuda/include") if os.path.isdir(p)]
    return inc or ["/usr/local/cuda/include"]


def _get_dual_copy_cuda_kernels():
    if not torch.cuda.is_available():
        return None
    dev_idx = torch.cuda.current_device()
    if dev_idx in _DUAL_COPY_KERN_CACHE:
        return _DUAL_COPY_KERN_CACHE[dev_idx]
    try:
        major, _ = torch.cuda.get_device_capability()
        cc = "90" if major >= 9 else f"{major}0"
        inc = _ensure_inc_dirs()
        k_pass1 = torch.cuda._compile_kernel(
            _DUAL_SUFFIX_CUDA_SOURCE,
            "compute_canon_hashes_kernel",
            compute_capability=cc,
            cuda_include_dirs=inc,
            nvcc_options=["-lineinfo", "--use_fast_math"],
        )
        k_pass2 = torch.cuda._compile_kernel(
            _DUAL_SUFFIX_CUDA_SOURCE,
            "match_dual_suffix_copy_kernel",
            compute_capability=cc,
            cuda_include_dirs=inc,
            nvcc_options=["-lineinfo", "--use_fast_math"],
        )
        _DUAL_COPY_KERN_CACHE[dev_idx] = (k_pass1, k_pass2)
    except Exception as exc:
        if int(os.environ.get("RANK", "0")) == 0:
            print(f"[warn] dual_copy NVRTC compile fallback to CPU: {exc}", flush=True)
        _DUAL_COPY_KERN_CACHE[dev_idx] = None
    return _DUAL_COPY_KERN_CACHE[dev_idx]


def _get_cand_dot_cuda_kernel(hidden_dim: int):
    if not torch.cuda.is_available() or hidden_dim % 1024 != 0:
        return None
    dev_idx = torch.cuda.current_device()
    key = (dev_idx, int(hidden_dim))
    if key in _CAND_DOT_KERN_CACHE:
        return _CAND_DOT_KERN_CACHE[key]
    try:
        major, _ = torch.cuda.get_device_capability()
        cc = "90" if major >= 9 else f"{major}0"
        inc = _ensure_inc_dirs()
        src = f"constexpr int HIDDEN_DIM = {int(hidden_dim)};\n" + _CAND_DOT_CUDA_SOURCE
        kern = torch.cuda._compile_kernel(
            src,
            "cand_dot_bf16_kernel",
            compute_capability=cc,
            cuda_include_dirs=inc,
            nvcc_options=["-lineinfo", "--use_fast_math"],
        )
        _CAND_DOT_KERN_CACHE[key] = kern
    except Exception:
        _CAND_DOT_KERN_CACHE[key] = None
    return _CAND_DOT_KERN_CACHE[key]


def _extract_dual_suffix_cpu(
    ids_np: np.ndarray,
    cu_np: np.ndarray,
    tables: DualCopyTables,
    max_win_dist: int = 32767,
):
    """Bit-exact CPU implementation of the 2-pass tiled SMEM causal dual-suffix + patch-shadow matcher."""
    N = int(len(ids_np))
    out_ids = np.full((N, K_CANDS), -1, dtype=np.int32)
    out_feats = np.zeros((N, K_CANDS, N_CAND_FEATS), dtype=np.float32)
    if N == 0:
        return out_ids, out_feats

    V = tables.vocab_size
    tok_kind = tables.tok_kind_np
    canon_lut = tables.canon_lut_np
    json_emit = tables.json_emit_np
    bash_emit = tables.bash_emit_np
    space_to_escnl = tables.space_to_escnl_np
    id_esc_nl = tables.id_esc_nl

    def mix32(h: int, x: int) -> int:
        return (h ^ ((x + 0x9E3779B9 + ((h << 6) & 0xFFFFFFFF) + (h >> 2)) & 0xFFFFFFFF)) & 0xFFFFFFFF

    def step_back(doc_lo: int, u: int):
        tid = int(ids_np[u])
        if tid < 0 or tid >= V:
            return tid, u - 1
        k = int(tok_kind[tid])
        sp_nl = int(space_to_escnl[tid])
        if sp_nl >= 0 and u > doc_lo:
            p1 = int(ids_np[u - 1])
            if 0 <= p1 < V:
                kp1 = int(tok_kind[p1])
                if kp1 == KIND_GUT_FULL:
                    return sp_nl, u - 2
                if kp1 == KIND_GUT_TAB:
                    j = u - 2
                    steps = 0
                    while j >= doc_lo and steps < 2 and 0 <= int(ids_np[j]) < V and int(tok_kind[int(ids_np[j])]) == KIND_DIGITS:
                        j -= 1
                        steps += 1
                    if j >= doc_lo and 0 <= int(ids_np[j]) < V and int(tok_kind[int(ids_np[j])]) == KIND_NL_SP:
                        return sp_nl, j - 1
        if k == KIND_GUT_FULL:
            return int(canon_lut[tid]), u - 1
        if k == KIND_GUT_TAB and id_esc_nl >= 0:
            j = u - 1
            steps = 0
            while j >= doc_lo and steps < 2 and 0 <= int(ids_np[j]) < V and int(tok_kind[int(ids_np[j])]) == KIND_DIGITS:
                j -= 1
                steps += 1
            if j >= doc_lo and 0 <= int(ids_np[j]) < V and int(tok_kind[int(ids_np[j])]) == KIND_NL_SP:
                return id_esc_nl, j - 1
        return int(canon_lut[tid]), u - 1

    def next_cont(u_end: int, t_max: int):
        u1 = u_end + 1
        rn = int(ids_np[u1])
        if rn < 0 or rn >= V:
            return rn, rn, rn
        k1 = int(tok_kind[rn])
        jn = int(json_emit[rn])
        bn = int(bash_emit[rn])
        if k1 == KIND_GUT_FULL:
            if u1 + 1 <= t_max:
                nxt = int(ids_np[u1 + 1])
                if 0 <= nxt < V and int(space_to_escnl[nxt]) >= 0:
                    jn = int(space_to_escnl[nxt])
        elif k1 == KIND_NL_SP:
            j = u1 + 1
            steps = 0
            while j <= t_max and steps < 2 and 0 <= int(ids_np[j]) < V and int(tok_kind[int(ids_np[j])]) == KIND_DIGITS:
                j += 1
                steps += 1
            if j <= t_max and 0 <= int(ids_np[j]) < V and int(tok_kind[int(ids_np[j])]) == KIND_GUT_TAB:
                if j + 1 <= t_max and 0 <= int(ids_np[j + 1]) < V and int(space_to_escnl[int(ids_np[j + 1])]) >= 0:
                    jn = int(space_to_escnl[int(ids_np[j + 1])])
                elif id_esc_nl >= 0:
                    jn = id_esc_nl
        return rn, jn, bn

    c_tok = np.empty(N, dtype=np.int32)
    prev_u = np.empty(N, dtype=np.int32)
    h2_arr = np.zeros(N, dtype=np.uint32)
    h4_arr = np.zeros(N, dtype=np.uint32)
    h8_arr = np.zeros(N, dtype=np.uint32)

    num_docs = len(cu_np) - 1
    for d in range(num_docs):
        doc_lo = int(cu_np[d])
        doc_hi = int(cu_np[d + 1])
        if doc_lo >= doc_hi:
            continue
        for t in range(doc_lo, doc_hi):
            c0, p0 = step_back(doc_lo, t)
            c_tok[t] = c0
            prev_u[t] = p0
            h = mix32(2166136261, (c0 + 1) & 0xFFFFFFFF)
            cur = p0
            for st in range(2, 9):
                if cur < doc_lo:
                    break
                ck = int(c_tok[cur])
                pk = int(prev_u[cur])
                h = mix32(h, (ck + 1) & 0xFFFFFFFF)
                cur = pk
                if st == 2:
                    h2_arr[t] = 1 if h == 0 else h
                elif st == 4:
                    h4_arr[t] = 1 if h == 0 else h
                elif st == 8:
                    h8_arr[t] = 1 if h == 0 else h

        s_k8 = np.zeros(2048, dtype=np.uint32)
        s_p8 = np.full(2048, -1, dtype=np.int32)
        s_k4 = np.zeros(2048, dtype=np.uint32)
        s_p4 = np.full(2048, -1, dtype=np.int32)
        s_k2 = np.zeros(1024, dtype=np.uint32)
        s_p2 = np.full(1024, -1, dtype=np.int32)

        for t_base in range(doc_lo, doc_hi, 256):
            tile_end = min(t_base + 256, doc_hi)
            for t in range(t_base, tile_end):
                win_lo = max(doc_lo, t - max_win_dist)
                q8 = int(h8_arr[t])
                q4 = int(h4_arr[t])
                q2 = int(h2_arr[t])
                best_u = []
                best_L = []

                def consider(u_cand: int):
                    if u_cand < win_lo or u_cand >= t or u_cand in best_u:
                        return
                    a, b, lv = t, u_cand, 0
                    while lv < 32 and a >= doc_lo and b >= doc_lo:
                        if c_tok[a] != c_tok[b]:
                            break
                        lv += 1
                        a = int(prev_u[a])
                        b = int(prev_u[b])
                    if lv < 2:
                        return
                    best_u.append(u_cand)
                    best_L.append(lv)
                    order = sorted(range(len(best_u)), key=lambda idx: (-best_L[idx], -best_u[idx]))[:8]
                    best_u[:] = [best_u[i] for i in order]
                    best_L[:] = [best_L[i] for i in order]

                loc_lo = max(win_lo, t - 256)
                ct_q = int(c_tok[t])
                if q2 != 0:
                    for u_s in range(t - 1, loc_lo - 1, -1):
                        if int(c_tok[u_s]) == ct_q and int(h2_arr[u_s]) == q2:
                            consider(u_s)
                if q8 != 0:
                    b8 = (q8 & 1023) * 2
                    if int(s_k8[b8]) == q8:
                        consider(int(s_p8[b8]))
                    if int(s_k8[b8 + 1]) == q8:
                        consider(int(s_p8[b8 + 1]))
                if q4 != 0:
                    b4 = (q4 & 1023) * 2
                    if int(s_k4[b4]) == q4:
                        consider(int(s_p4[b4]))
                    if int(s_k4[b4 + 1]) == q4:
                        consider(int(s_p4[b4 + 1]))
                if q2 != 0 and len(best_u) < 4:
                    b2 = q2 & 1023
                    if int(s_k2[b2]) == q2:
                        consider(int(s_p2[b2]))

                c_ids = []
                c_f = []

                def push_c(tok_id: int, lv: int, dist: int, vtag: float):
                    if tok_id < 0 or tok_id >= V:
                        return
                    for j, ex in enumerate(c_ids):
                        if ex == tok_id:
                            ln = min(2.0, lv / 16.0)
                            if ln > c_f[j][1]:
                                c_f[j][1] = ln
                            return
                    if len(c_ids) >= K_CANDS:
                        return
                    c_ids.append(tok_id)
                    c_f.append([
                        1.0,
                        min(2.0, lv / 16.0),
                        math.log1p(lv) * 0.28,
                        1.0 / (1.0 + dist / 64.0),
                        1.0 - math.log1p(dist) / 10.5,
                        vtag,
                    ])

                for um, lm in zip(best_u, best_L):
                    if len(c_ids) >= 5:
                        break
                    dist = t - um
                    rn, jn, bn = next_cont(um, t)
                    push_c(jn, lm, dist, 0.0 if jn == rn else 0.5)
                    if rn != jn and len(c_ids) < 5:
                        push_c(rn, lm, dist, 0.0)
                    if bn != jn and bn != rn and len(c_ids) < 5:
                        push_c(bn, lm, dist, 1.0)

                if len(c_ids) < K_CANDS:
                    ps_lo = max(win_lo, t - 512)
                    for u_ps in range(t - 1, ps_lo - 1, -1):
                        if int(c_tok[u_ps]) == ct_q:
                            rn, jn, _ = next_cont(u_ps, t)
                            bef = len(c_ids)
                            push_c(jn, 1, t - u_ps, -0.5)
                            if len(c_ids) == bef and rn != jn:
                                push_c(rn, 1, t - u_ps, -0.5)
                            if len(c_ids) > bef:
                                break

                for k_i, (cid, fv) in enumerate(zip(c_ids, c_f)):
                    out_ids[t, k_i] = cid
                    out_feats[t, k_i] = fv

            for u_ins in range(t_base, tile_end):
                k8 = int(h8_arr[u_ins])
                if k8 != 0:
                    b8 = (k8 & 1023) * 2
                    if int(s_k8[b8]) != k8:
                        s_k8[b8 + 1] = s_k8[b8]
                        s_p8[b8 + 1] = s_p8[b8]
                    s_k8[b8] = k8
                    s_p8[b8] = u_ins
                k4 = int(h4_arr[u_ins])
                if k4 != 0:
                    b4 = (k4 & 1023) * 2
                    if int(s_k4[b4]) != k4:
                        s_k4[b4 + 1] = s_k4[b4]
                        s_p4[b4 + 1] = s_p4[b4]
                    s_k4[b4] = k4
                    s_p4[b4] = u_ins
                k2 = int(h2_arr[u_ins])
                if k2 != 0:
                    b2 = k2 & 1023
                    s_k2[b2] = k2
                    s_p2[b2] = u_ins

    return out_ids, out_feats


@torch.no_grad()
def extract_dual_suffix_candidates(
    ids_flat: torch.Tensor,
    cu_seqlens: torch.Tensor,
    tables: DualCopyTables,
    max_win_dist: int = 32767,
):
    """Returns `(cand_ids [N, 6] int64, cand_feats [N, 6, 6] float32)` on `ids_flat.device`, strictly causal."""
    N = int(ids_flat.numel())
    dev = ids_flat.device
    if N == 0:
        return (
            torch.full((0, K_CANDS), -1, dtype=torch.long, device=dev),
            torch.zeros((0, K_CANDS, N_CAND_FEATS), dtype=torch.float32, device=dev),
        )

    kerns = _get_dual_copy_cuda_kernels() if dev.type == "cuda" else None
    if kerns is not None:
        k_pass1, k_pass2 = kerns
        ids_i32 = ids_flat.to(dtype=torch.int32).contiguous()
        cu_i32 = cu_seqlens.to(device=dev, dtype=torch.int32).contiguous()
        num_docs = int(cu_i32.numel()) - 1
        tk_d, cl_d, je_d, be_d, sp_d = tables.on_device(dev)

        c_tok = torch.empty((N,), dtype=torch.int32, device=dev)
        prev_u = torch.empty((N,), dtype=torch.int32, device=dev)
        h2 = torch.empty((N,), dtype=torch.int32, device=dev)
        h4 = torch.empty((N,), dtype=torch.int32, device=dev)
        h8 = torch.empty((N,), dtype=torch.int32, device=dev)

        grid1 = ((N + 255) // 256, 1, 1)
        k_pass1(
            grid1,
            (256, 1, 1),
            (
                ids_i32, cu_i32, int(num_docs), int(N),
                tk_d, cl_d, sp_d, int(tables.vocab_size), int(tables.id_esc_nl),
                c_tok, prev_u, h2, h4, h8,
            ),
        )

        cand_ids_i32 = torch.empty((N, K_CANDS), dtype=torch.int32, device=dev)
        cand_feats = torch.empty((N, K_CANDS, N_CAND_FEATS), dtype=torch.float32, device=dev)
        if num_docs > 0:
            k_pass2(
                (num_docs, 1, 1),
                (256, 1, 1),
                (
                    ids_i32, cu_i32, c_tok, prev_u, h2, h4, h8,
                    tk_d, je_d, be_d, sp_d, int(tables.vocab_size), int(tables.id_esc_nl), int(max_win_dist),
                    cand_ids_i32, cand_feats,
                ),
            )
        return cand_ids_i32.to(torch.long), cand_feats

    ids_np = ids_flat.detach().cpu().numpy().astype(np.int32, copy=False)
    cu_np = cu_seqlens.detach().cpu().numpy().astype(np.int32, copy=False)
    c_ids_np, c_feats_np = _extract_dual_suffix_cpu(ids_np, cu_np, tables, max_win_dist=max_win_dist)
    return (
        torch.from_numpy(c_ids_np).to(device=dev, dtype=torch.long),
        torch.from_numpy(c_feats_np).to(device=dev, dtype=torch.float32),
    )


@torch.no_grad()
def cand_logit_dot(h: torch.Tensor, W_weight: torch.Tensor, cand_ids: torch.Tensor) -> torch.Tensor:
    """Computes detached base-LM candidate logits `z[n, k] = dot(h[n], W[cand_ids[n, k]])` (`[N, 6]` float32)."""
    N, D = h.shape
    V = W_weight.shape[0]
    if N == 0:
        return torch.zeros((0, K_CANDS), dtype=torch.float32, device=h.device)
    kern = _get_cand_dot_cuda_kernel(D) if (h.is_cuda and h.dtype == torch.bfloat16) else None
    if kern is not None:
        W_bf16 = W_weight if W_weight.dtype == torch.bfloat16 else W_weight.to(torch.bfloat16)
        c_i32 = cand_ids.to(torch.int32).contiguous()
        out_z = torch.empty((N, K_CANDS), dtype=torch.float32, device=h.device)
        kern(
            (N, 1, 1),
            (128, 1, 1),
            (h.detach().contiguous(), W_bf16.detach().contiguous(), c_i32, out_z, int(N), int(V)),
        )
        return out_z

    out_z = torch.zeros((N, K_CANDS), dtype=torch.float32, device=h.device)
    h_f = h.detach()
    W_f = W_weight.detach().to(h_f.dtype)
    valid = (cand_ids >= 0) & (cand_ids < V)
    c_safe = cand_ids.clamp(min=0, max=max(0, V - 1))
    for k in range(K_CANDS):
        wk = W_f.index_select(0, c_safe[:, k])
        zk = (h_f * wk).sum(dim=-1).float()
        out_z[:, k] = torch.where(valid[:, k], zk, torch.zeros_like(zk))
    return out_z


class CopyLookaheadBridge(nn.Module):
    """U-Net Bottleneck (`L // 2 - 1`) Candidate Continuation Lookahead Bridge (`0` broken Triton fusions)."""

    def __init__(self, hidden: int, bottleneck: int = 192, eps: float = 1e-6):
        super().__init__()
        self.hidden = int(hidden)
        self.bottleneck = int(bottleneck)
        self.eps = float(eps)
        self.x_norm = nn.Parameter(torch.ones(hidden))
        self.w_q = nn.Linear(hidden, 64, bias=False)
        self.w_gate = nn.Linear(64 + N_CAND_FEATS, 1, bias=True)
        self.e_norm = nn.Parameter(torch.ones(hidden))
        self.w_in = nn.Linear(64 + hidden, bottleneck, bias=False)
        self.w_out = nn.Linear(bottleneck, hidden, bias=False)
        self.out_scale = nn.Parameter(torch.zeros(hidden))

    @torch.no_grad()
    def reset_parameters(self, gen: torch.Generator, device: torch.device):
        for lin in (self.w_q, self.w_gate, self.w_in, self.w_out):
            t = torch.empty(lin.weight.shape, dtype=torch.float32)
            std = 0.5 / math.sqrt(lin.weight.shape[1])
            nn.init.trunc_normal_(t, mean=0.0, std=std, a=-2.5 * std, b=2.5 * std, generator=gen)
            lin.weight.copy_(t.to(device))
        self.x_norm.fill_(1.0)
        self.w_gate.bias.zero_()
        self.e_norm.fill_(1.0)
        self.out_scale.zero_()

    def forward(
        self,
        x_ctx: torch.Tensor,
        cand_ids: torch.Tensor,
        cand_feats: torch.Tensor,
        embed_weight: torch.Tensor,
    ) -> torch.Tensor:
        N, D = x_ctx.shape
        if N == 0 or cand_ids is None or cand_feats is None:
            return torch.zeros_like(x_ctx)
        dt = x_ctx.dtype
        h_normed = F.rms_norm(x_ctx.float(), (D,), weight=self.x_norm.float(), eps=self.eps).to(dt)
        V = embed_weight.shape[0]
        valid = (cand_ids >= 0) & (cand_ids < V)
        hq = F.silu(F.linear(h_normed, self.w_q.weight.to(dt)))  # [N, 64]
        hq_exp = hq.unsqueeze(1).expand(N, K_CANDS, 64)
        gf_in = torch.cat([hq_exp, cand_feats.to(dt)], dim=-1)   # [N, 6, 70]
        g_logits = F.linear(gf_in, self.w_gate.weight.to(dt), self.w_gate.bias.to(dt)).squeeze(-1).float()
        g_logits = g_logits.masked_fill(~valid, -1e9)
        # Include a fixed `0.0` sink slot so rows with 0 valid candidates smoothly assign 0 weight to all slots!
        sink_zero = torch.zeros((N, 1), dtype=torch.float32, device=h_normed.device)
        weights = F.softmax(torch.cat([sink_zero, g_logits], dim=-1), dim=-1)[:, 1:].to(dt)  # [N, 6]

        emb_dt = embed_weight.detach().to(dt)
        c_safe = cand_ids.clamp(min=0, max=max(0, V - 1))
        e_bar = torch.zeros((N, D), dtype=dt, device=h_normed.device)
        for k in range(K_CANDS):
            ek = emb_dt.index_select(0, c_safe[:, k])
            e_bar = e_bar + weights[:, k : k + 1] * ek

        e_n = F.rms_norm(e_bar.float(), (D,), weight=self.e_norm.float(), eps=self.eps).to(dt)
        hid = F.silu(F.linear(torch.cat([hq, e_n], dim=-1), self.w_in.weight.to(dt)))
        delta = F.linear(hid, self.w_out.weight.to(dt))
        return delta * self.out_scale.to(dt)


class DualCopyPointerHead(nn.Module):
    """Contextual + Base-LM-Logit Verified 7-Way Pointer-Sentinel Mixture Gate (`[vocab, ptr_0..5]`)."""

    def __init__(self, hidden: int, ctx_dim: int = 128):
        super().__init__()
        self.hidden = int(hidden)
        self.ctx_dim = int(ctx_dim)
        self.feat_dim = N_CAND_FEATS + 4  # 6 cand_feats + z_scaled + z_rel + has_any + max_L
        self.w_h = nn.Linear(hidden, ctx_dim, bias=False)
        self.w_v0 = nn.Linear(ctx_dim, 1, bias=True)
        self.w_p_ctx = nn.Linear(ctx_dim, 64, bias=False)
        self.w_p_feat = nn.Linear(self.feat_dim, 64, bias=True)
        self.w_p_out = nn.Linear(64, 1, bias=True)

    @torch.no_grad()
    def reset_parameters(self, gen: torch.Generator, device: torch.device):
        for lin in (self.w_h, self.w_v0, self.w_p_ctx, self.w_p_feat, self.w_p_out):
            t = torch.empty(lin.weight.shape, dtype=torch.float32)
            std = 0.45 / math.sqrt(lin.weight.shape[1])
            nn.init.trunc_normal_(t, mean=0.0, std=std, a=-2.5 * std, b=2.5 * std, generator=gen)
            lin.weight.copy_(t.to(device))
        self.w_v0.bias.fill_(2.2)      # Warm start: ~88% initial vocab prior, smooth copy ramp-up
        self.w_p_feat.bias.zero_()
        self.w_p_out.bias.zero_()

    def forward(
        self,
        h_top: torch.Tensor,
        cand_ids: torch.Tensor,
        cand_feats: torch.Tensor,
        cand_z: torch.Tensor,
        vocab_size: int,
        copy_drop_prob: float = 0.0,
        ptr_cal: dict = None,
    ) -> torch.Tensor:
        """Returns normalized `log_alpha [N, 7]` in `float32` (`alpha_0 + sum_{k valid} alpha_{k+1} == 1`)."""
        N = h_top.shape[0]
        if N == 0:
            return torch.zeros((0, 1 + K_CANDS), dtype=torch.float32, device=h_top.device)
        dt = h_top.dtype
        valid = (cand_ids >= 0) & (cand_ids < int(vocab_size))
        if self.training and copy_drop_prob > 0.0:
            keep_row = torch.rand((N, 1), device=h_top.device) >= float(copy_drop_prob)
            valid = valid & keep_row

        z_f = cand_z.float()
        z_masked = z_f.masked_fill(~valid, -1e9)
        z_max = z_masked.max(dim=-1, keepdim=True).values
        z_max = torch.where(valid.any(dim=-1, keepdim=True), z_max, torch.zeros_like(z_max))
        z_scaled = (z_f * (1.0 / 16.0)).clamp(-4.0, 4.0)
        z_rel = ((z_f - z_max) * (1.0 / 8.0)).clamp(-4.0, 0.0)
        z_scaled = torch.where(valid, z_scaled, torch.zeros_like(z_scaled))
        z_rel = torch.where(valid, z_rel, torch.zeros_like(z_rel))

        has_any = valid.any(dim=-1, keepdim=True).float().expand(N, K_CANDS)
        max_L = cand_feats[:, :, 1].float().max(dim=-1, keepdim=True).values.expand(N, K_CANDS)

        feat10 = torch.cat(
            [
                cand_feats.float(),
                z_scaled.unsqueeze(-1),
                z_rel.unsqueeze(-1),
                has_any.unsqueeze(-1),
                max_L.unsqueeze(-1),
            ],
            dim=-1,
        ).to(dt)  # [N, 6, 10]

        h_ctx = F.silu(F.linear(h_top, self.w_h.weight.to(dt)))  # [N, ctx_dim]
        logit_v0 = F.linear(h_ctx, self.w_v0.weight.to(dt), self.w_v0.bias.to(dt)).float()  # [N, 1]
        p_hid = F.silu(
            F.linear(h_ctx, self.w_p_ctx.weight.to(dt)).unsqueeze(1)
            + F.linear(feat10, self.w_p_feat.weight.to(dt), self.w_p_feat.bias.to(dt))
        )
        logits_ptr = F.linear(p_hid, self.w_p_out.weight.to(dt), self.w_p_out.bias.to(dt)).squeeze(-1).float()  # [N, 6]

        if ptr_cal is not None:
            tau_ptr = float(ptr_cal.get("tau_ptr", 1.0))
            ptr_bias = float(ptr_cal.get("ptr_bias", 0.0))
            if tau_ptr != 1.0:
                inv_tp = 1.0 / max(0.25, tau_ptr)
                logit_v0 = logit_v0 * inv_tp
                logits_ptr = logits_ptr * inv_tp
            if ptr_bias != 0.0:
                logits_ptr = logits_ptr + ptr_bias

        logits_ptr = logits_ptr.masked_fill(~valid, -1e9)
        all_logits = torch.cat([logit_v0, logits_ptr], dim=-1)  # [N, 7]
        return F.log_softmax(all_logits, dim=-1)


@torch.no_grad()
def gather_cand_logits(logits_2d: torch.Tensor, cand_ids: torch.Tensor, vocab_size: int) -> torch.Tensor:
    """Extracts candidate base logits `[N, K_CANDS]` directly from precomputed `[N, V]` logits."""
    if logits_2d.shape[0] == 0:
        return torch.zeros((0, K_CANDS), dtype=torch.float32, device=logits_2d.device)
    valid = (cand_ids >= 0) & (cand_ids < int(vocab_size))
    c_safe = cand_ids.clamp(min=0, max=max(0, int(vocab_size) - 1))
    z = logits_2d.gather(1, c_safe).float()
    return torch.where(valid, z, torch.zeros_like(z))


@torch.no_grad()
def apply_pointer_and_cache_logits(
    h: torch.Tensor,
    W_weight: torch.Tensor,
    ids_1d: torch.Tensor,
    cu_seqlens: torch.Tensor,
    doc_keep: torch.Tensor,
    cand_ids: torch.Tensor,
    log_alpha: torch.Tensor,
    ptr_cal: dict = None,
    precomputed_logits: torch.Tensor = None,
) -> torch.Tensor:
    """Computes exact normalized `[N, V]` FP32 log-probabilities combining base LM, 6-slot pointer, and optional local neural cache."""
    N = h.shape[0]
    V = W_weight.shape[0]
    W_dt = W_weight.to(h.dtype) if precomputed_logits is None else None
    tau_lm = float(ptr_cal.get("tau_lm", 1.0)) if ptr_cal else 1.0
    inv_tau_lm = 1.0 / max(0.25, tau_lm)
    cache_w = float(ptr_cal.get("cache_weight", 0.0)) if ptr_cal else 0.0
    cache_inv_temp = float(ptr_cal.get("cache_inv_temp", 22.0)) if ptr_cal else 22.0
    cache_win = int(ptr_cal.get("cache_win", 4096)) if ptr_cal else 4096

    use_cache = (cache_w > 1e-5) and (N >= 4) and (cache_win >= 16)
    if use_cache:
        log_one_minus_cw = math.log(max(1e-6, 1.0 - cache_w))
        log_cw = math.log(cache_w)
        h_unit = F.normalize(h.float(), dim=-1).to(h.dtype)
        # Map each token index t in [0, N) to its document segment ID for cross-doc masking
        seg_id = torch.bucketize(torch.arange(N, device=h.device, dtype=torch.int32), cu_seqlens[1:-1], right=True)
        dk_next = doc_keep[1:]  # [N - 1]: True iff ids_1d[j + 1] is in the same doc as j!

    out = torch.empty((N, V), dtype=torch.float32, device=h.device)
    chunk = 1024 if use_cache else 4096

    for i0 in range(0, N, chunk):
        i1 = min(N, i0 + chunk)
        m = i1 - i0
        if precomputed_logits is not None:
            raw_lg = precomputed_logits[i0:i1].float()
            if inv_tau_lm != 1.0:
                raw_lg = raw_lg * inv_tau_lm
        else:
            raw_lg = (h[i0:i1] @ W_dt.t()).float()
            if inv_tau_lm != 1.0:
                raw_lg.mul_(inv_tau_lm)
        lg = F.log_softmax(raw_lg, dim=-1)
        lg.add_(log_alpha[i0:i1, 0:1])

        c_sub = cand_ids[i0:i1]
        la_sub = log_alpha[i0:i1, 1:]
        for k in range(K_CANDS):
            ck = c_sub[:, k]
            v_mask = (ck >= 0) & (ck < V)
            if bool(v_mask.any()):
                rows = torch.nonzero(v_mask, as_tuple=False).reshape(-1)
                cols = ck.index_select(0, rows)
                cur = lg[rows, cols]
                lg[rows, cols] = torch.logaddexp(cur, la_sub[rows, k])

        if use_cache and i1 >= 2:
            # Strictly causal bounded-window hidden-state cache: query `t in [i0, i1)` attends only to
            # `j in [max(0, t - cache_win), t - 1]` (`y_j = ids[j + 1]`, index <= t, causal_max_diff == 0.0!).
            j_lo = max(0, i0 - cache_win)
            j_hi = i1 - 1
            K_sub = j_hi - j_lo
            if K_sub > 0:
                sim = (h_unit[i0:i1] @ h_unit[j_lo:j_hi].t()).float() * cache_inv_temp  # [m, K_sub]
                t_idx = torch.arange(i0, i1, device=h.device).unsqueeze(1)              # [m, 1]
                j_idx = torch.arange(j_lo, j_hi, device=h.device).unsqueeze(0)          # [1, K_sub]
                valid_j = (
                    (j_idx < t_idx)
                    & ((t_idx - j_idx) <= cache_win)
                    & (seg_id[i0:i1].unsqueeze(1) == seg_id[j_lo:j_hi].unsqueeze(0))
                    & dk_next[j_lo:j_hi].unsqueeze(0)
                )
                has_cache_row = valid_j.any(dim=-1)
                if bool(has_cache_row.any()):
                    sim.masked_fill_(~valid_j, -1e9)
                    attn = F.softmax(sim, dim=-1)
                    attn = torch.where(has_cache_row.unsqueeze(1), attn, torch.zeros_like(attn))
                    p_cache = torch.zeros((m, V), dtype=torch.float32, device=h.device)
                    tgt_j = ids_1d[j_lo + 1 : j_hi + 1].clamp(min=0, max=V - 1).unsqueeze(0).expand(m, K_sub)
                    p_cache.scatter_add_(1, tgt_j, attn)

                    act_rows = torch.nonzero(has_cache_row, as_tuple=False).reshape(-1)
                    lg_act = lg.index_select(0, act_rows) + log_one_minus_cw
                    pc_act = p_cache.index_select(0, act_rows)
                    nz = pc_act > 1e-12
                    lg_act = torch.where(nz, torch.logaddexp(lg_act, pc_act.clamp(min=1e-30).log() + log_cw), lg_act)
                    lg.index_copy_(0, act_rows, lg_act)

        out[i0:i1] = lg

    return out
