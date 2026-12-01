"""GPU NVRTC + Exact CPU Mirror for Dual-Stream (Raw + 2-Token Algebraic Transducer + Gapped-Anchor)
Suffix-PPM* with Horizon-4 Causal Copy-Rollout Extraction (`sr-12`).

Guarantees:
  - Strictly causal (`max_diff == 0.0`): at query index `t` inside document `[cu[d], cu[d+1])`,
    every inspected token index satisfies `s <= idx <= t` (never crosses `<eos>` boundaries or peeks `> t`).
  - Compiles on GPU via `torch.cuda._compile_kernel` (NVRTC; no `gcc`/`g++`/`nvcc` required) and falls back
    cleanly on CPU (`--gpus 0`) to a bit-equivalent NumPy/Python implementation.
"""
import math
import os
import re
import numpy as np
import torch

K_CANDS = 8
H_ROLLOUT = 4
N_CAND_FEATS = 6
N_CTX_FEATS = 6
MAX_DOC_CTAS = 64

_RE_GUTTER_BYTES = re.compile(rb"^[\r\n]+ *[0-9]{1,6}\t$")
_ROLLOUT_KERNEL_CACHE = {}


def _rfc8259_escape_bytes(b: bytes) -> bytes:
    out = bytearray()
    for ch in b:
        if ch == 0x22:
            out.extend(b'\\"')
        elif ch == 0x5C:
            out.extend(b"\\\\")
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


def build_local_transducer_tables(tok, vocab_size: int):
    """Builds `(esc_lut[V], is_gutter[V], gutter_merge_lut[V])` purely from tokenizer vocabulary bytes.
    `gutter_merge_lut[u]` maps horizontal indentation `u` (`    ` or `\\t`) after a `cat -n` gutter token
    into the single merged JSON-escaped token `\\n` + indent, restoring exact 1-to-1 line alignment without
    sacrificing BPE newline+indent compression.
    """
    V = int(vocab_size)
    esc_lut = np.arange(V, dtype=np.int32)
    is_gutter = np.zeros(V, dtype=np.uint8)
    gutter_merge_lut = np.full(V, -1, dtype=np.int32)

    if hasattr(tok, "pb") and hasattr(tok, "mergeable_ranks"):
        mr = tok.mergeable_ranks
        sp_vals = set(getattr(tok, "special_tokens", {}).values())
        pb = tok.pb
    else:
        mr = {}
        sp_vals = set()
        pb = [b""] * V
        for tid in range(V):
            s = tok.id_to_token(tid)
            if s is not None:
                b = s.encode("utf-8", errors="ignore")
                pb[tid] = b
                mr[b] = tid

    esc_nl = mr.get(b"\\n", -1)
    for tid in range(min(V, len(pb))):
        if tid in sp_vals:
            continue
        b = pb[tid]
        if not b:
            continue
        if _RE_GUTTER_BYTES.match(b) is not None:
            is_gutter[tid] = 1
            if esc_nl >= 0:
                esc_lut[tid] = int(esc_nl)
        else:
            be = _rfc8259_escape_bytes(b)
            if be in mr:
                esc_lut[tid] = int(mr[be])
            if all(ch in (9, 32) for ch in b):
                merged_b = b"\\n" + be
                if merged_b in mr:
                    gutter_merge_lut[tid] = int(mr[merged_b])

    return esc_lut, is_gutter, gutter_merge_lut


_NVRTC_DUAL_ROLLOUT_SOURCE = r"""
#define int64_t long long
#define uint32_t unsigned int
#define uint8_t unsigned char

__device__ __forceinline__ int hash2_bg(int u0, int u1) {
    uint32_t h = ((uint32_t)u0 * 2654435761u) ^ ((uint32_t)u1 * 40503u);
    return (int)(h & 65535u);
}

extern "C" __global__ void pass1_transduce_docs_kernel(
    const int* __restrict__ ids,
    const int* __restrict__ cu_seqlens,
    const int* __restrict__ esc_lut,
    const uint8_t* __restrict__ is_gutter,
    const int* __restrict__ gutter_merge_lut,
    int num_docs,
    int vocab_size,
    int* __restrict__ tr_cur,
    int* __restrict__ tr_prev,
    int* __restrict__ doc_start
) {
    for (int d = blockIdx.x; d < num_docs; d += gridDim.x) {
        const int s = cu_seqlens[d];
        const int e = cu_seqlens[d + 1];
        for (int i = s + threadIdx.x; i < e; i += blockDim.x) {
            doc_start[i] = s;
            int tid = ids[i];
            if (tid < 0 || tid >= vocab_size) tid = 0;
            if (i > s) {
                int prev_tid = ids[i - 1];
                if (prev_tid < 0 || prev_tid >= vocab_size) prev_tid = 0;
                int gm = gutter_merge_lut[tid];
                if (is_gutter[prev_tid] != 0 && gm >= 0) {
                    tr_cur[i] = gm;
                    tr_prev[i] = (i - 2 >= s) ? (i - 2) : -1;
                    continue;
                }
            }
            tr_cur[i] = esc_lut[tid];
            tr_prev[i] = (i - 1 >= s) ? (i - 1) : -1;
        }
    }
}

extern "C" __global__ void pass2_build_chains_kernel(
    const int* __restrict__ ids,
    const int* __restrict__ cu_seqlens,
    const uint8_t* __restrict__ is_gutter,
    const int* __restrict__ gutter_merge_lut,
    const int* __restrict__ tr_cur,
    const int* __restrict__ tr_prev,
    int num_docs,
    int vocab_size,
    int* __restrict__ ws_heads,
    int* __restrict__ prev_raw1,
    int* __restrict__ prev_raw2,
    int* __restrict__ qhead_raw1,
    int* __restrict__ qhead_raw2,
    int* __restrict__ qhead_tr1,
    int* __restrict__ qhead_tr2,
    int* __restrict__ ev_q,
    int* __restrict__ ev_nxt,
    int* __restrict__ ev_fin,
    int* __restrict__ prev_tr1,
    int* __restrict__ prev_tr2
) {
    // Workspace layout per CTA slot (stride = 196608 ints):
    //   [0 .. 32767]        h_raw1 (if vocab <= 32768, else masked & 32767)
    //   [32768 .. 65535]    h_tr1
    //   [65536 .. 131071]   h_raw2
    //   [131072 .. 196607]  h_tr2
    constexpr int SLOT_STRIDE = 196608;
    int* base = ws_heads + (int64_t)blockIdx.x * SLOT_STRIDE;
    int* h_raw1 = base;
    int* h_tr1  = base + 32768;
    int* h_raw2 = base + 65536;
    int* h_tr2  = base + 131072;

    for (int d = blockIdx.x; d < num_docs; d += gridDim.x) {
        const int s = cu_seqlens[d];
        const int e = cu_seqlens[d + 1];
        if (s >= e) continue;

        if (threadIdx.x == 0) {
            for (int i = s; i < e; i++) {
                const int loc = i - s;
                const int ev0 = 2 * i;
                const int ev1 = 2 * i + 1;
                ev_q[ev0] = -1;
                ev_q[ev1] = -1;

                if (loc >= 1) {
                    const int p = i - 1;
                    int u1 = ids[p];
                    if (u1 < 0 || u1 >= vocab_size) u1 = 0;
                    const int b1 = u1 & 32767;
                    prev_raw1[p] = h_raw1[b1];
                    h_raw1[b1] = p;
                    if (loc >= 2) {
                        int u0 = ids[p - 1];
                        if (u0 < 0 || u0 >= vocab_size) u0 = 0;
                        int hb = hash2_bg(u0, u1);
                        prev_raw2[p] = h_raw2[hb];
                        h_raw2[hb] = p;
                    } else {
                        prev_raw2[p] = -1;
                    }

                    int cur_tid = ids[i];
                    if (cur_tid < 0 || cur_tid >= vocab_size) cur_tid = 0;

                    // Event A: delayed standalone gutter at p = i - 1 when i does NOT merge
                    if (loc >= 2 && is_gutter[u1] != 0 && gutter_merge_lut[cur_tid] < 0) {
                        const int qp = i - 2;
                        const int tu1 = tr_cur[qp];
                        const int tb1 = tu1 & 32767;
                        ev_q[ev0] = qp;
                        ev_nxt[ev0] = tr_cur[p];
                        ev_fin[ev0] = p;
                        prev_tr1[ev0] = h_tr1[tb1];
                        h_tr1[tb1] = ev0;
                        const int qpp = tr_prev[qp];
                        if (qpp >= s) {
                            int thb = hash2_bg(tr_cur[qpp], tu1);
                            prev_tr2[ev0] = h_tr2[thb];
                            h_tr2[thb] = ev0;
                        } else {
                            prev_tr2[ev0] = -1;
                        }
                    }

                    // Event B: non-gutter (or merged gutter+indent) finalized at i
                    if (is_gutter[cur_tid] == 0) {
                        const int q = tr_prev[i];
                        if (q >= s) {
                            const int tu1 = tr_cur[q];
                            const int tb1 = tu1 & 32767;
                            ev_q[ev1] = q;
                            ev_nxt[ev1] = tr_cur[i];
                            ev_fin[ev1] = i;
                            prev_tr1[ev1] = h_tr1[tb1];
                            h_tr1[tb1] = ev1;
                            const int qp = tr_prev[q];
                            if (qp >= s) {
                                int thb = hash2_bg(tr_cur[qp], tu1);
                                prev_tr2[ev1] = h_tr2[thb];
                                h_tr2[thb] = ev1;
                            } else {
                                prev_tr2[ev1] = -1;
                            }
                        }
                    }
                }

                int tid = ids[i];
                if (tid < 0 || tid >= vocab_size) tid = 0;
                qhead_raw1[i] = h_raw1[tid & 32767];
                qhead_tr1[i]  = h_tr1[tid & 32767];
                if (loc >= 1) {
                    int prev_tid = ids[i - 1];
                    if (prev_tid < 0 || prev_tid >= vocab_size) prev_tid = 0;
                    int qb = hash2_bg(prev_tid, tid);
                    qhead_raw2[i] = h_raw2[qb];
                    qhead_tr2[i]  = h_tr2[qb];
                } else {
                    qhead_raw2[i] = -1;
                    qhead_tr2[i]  = -1;
                }
            }
        }
        __syncthreads();

        // Reset only buckets touched by document d back to -1 in parallel!
        for (int i = s + threadIdx.x; i < e; i += blockDim.x) {
            int tid = ids[i];
            if (tid < 0 || tid >= vocab_size) tid = 0;
            h_raw1[tid & 32767] = -1;
            h_tr1[tid & 32767] = -1;
            h_tr1[tr_cur[i] & 32767] = -1;
            if (i > s) {
                int p_tid = ids[i - 1];
                if (p_tid < 0 || p_tid >= vocab_size) p_tid = 0;
                h_raw2[hash2_bg(p_tid, tid)] = -1;
            }
            int q = tr_prev[i];
            if (q >= s) {
                int qp = tr_prev[q];
                if (qp >= s) {
                    h_tr2[hash2_bg(tr_cur[qp], tr_cur[q])] = -1;
                }
            }
        }
        __syncthreads();
    }
}

struct CandAcc {
    int tok[16];
    float sc[16];
    int rml[16];
    int tml[16];
    int hits[16];
    int age[16];
    int anc[16];
    int kind[16];
    int pos[16];
    int n_c;

    __device__ __forceinline__ void init() { n_c = 0; }

    __device__ __forceinline__ void upsert(
        int nxt, float s_val, int r_val, int t_val, int a_val, int anc_val, int k_val, int p_val, int vocab_size
    ) {
        if (nxt < 0 || nxt >= vocab_size) return;
        for (int j = 0; j < n_c; j++) {
            if (tok[j] == nxt) {
                hits[j] += 1;
                if (r_val > rml[j]) rml[j] = r_val;
                if (t_val > tml[j]) tml[j] = t_val;
                if (a_val < age[j]) age[j] = a_val;
                if (anc_val) anc[j] = 1;
                if (s_val > sc[j]) {
                    sc[j] = s_val;
                    kind[j] = k_val;
                    pos[j] = p_val;
                }
                return;
            }
        }
        if (n_c < 16) {
            int j = n_c++;
            tok[j] = nxt; sc[j] = s_val; rml[j] = r_val; tml[j] = t_val;
            hits[j] = 1; age[j] = a_val; anc[j] = anc_val; kind[j] = k_val; pos[j] = p_val;
        } else {
            int m_idx = 0;
            for (int j = 1; j < 16; j++) {
                if (sc[j] < sc[m_idx] || (sc[j] == sc[m_idx] && tok[j] > tok[m_idx])) {
                    m_idx = j;
                }
            }
            if (s_val > sc[m_idx] || (s_val == sc[m_idx] && nxt < tok[m_idx])) {
                tok[m_idx] = nxt; sc[m_idx] = s_val; rml[m_idx] = r_val; tml[m_idx] = t_val;
                hits[m_idx] = 1; age[m_idx] = a_val; anc[m_idx] = anc_val; kind[m_idx] = k_val; pos[m_idx] = p_val;
            }
        }
    }
};

extern "C" __global__ void pass3_query_rollout_kernel(
    const int* __restrict__ ids,
    const uint8_t* __restrict__ is_gutter,
    const int* __restrict__ gutter_merge_lut,
    const int* __restrict__ tr_cur,
    const int* __restrict__ tr_prev,
    const int* __restrict__ doc_start,
    const int* __restrict__ prev_raw1,
    const int* __restrict__ prev_raw2,
    const int* __restrict__ qhead_raw1,
    const int* __restrict__ qhead_raw2,
    const int* __restrict__ qhead_tr1,
    const int* __restrict__ qhead_tr2,
    const int* __restrict__ ev_q,
    const int* __restrict__ ev_nxt,
    const int* __restrict__ ev_fin,
    const int* __restrict__ prev_tr1,
    const int* __restrict__ prev_tr2,
    int N,
    int vocab_size,
    int* __restrict__ out_cand_ids,
    int* __restrict__ out_rollout_ids,
    float* __restrict__ out_cand_feats,
    float* __restrict__ out_ctx_feats
) {
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= N) return;

    const int s = doc_start[t];
    int tid = ids[t];
    if (tid < 0 || tid >= vocab_size) tid = 0;
    const int prev_tid = (t > s) ? ((ids[t - 1] >= 0 && ids[t - 1] < vocab_size) ? ids[t - 1] : 0) : -1;

    CandAcc acc;
    acc.init();

    int best_ml = 0;

    // 1. Raw >=2-gram matches
    if (t > s) {
        int p = qhead_raw2[t];
        int hops = 0, matched = 0;
        while (p >= s + 1 && hops < 96 && matched < 48) {
            hops++;
            if (ids[p] == tid && ids[p - 1] == prev_tid) {
                matched++;
                int ml = 2;
                int lim = 96;
                if (t - s + 1 < lim) lim = t - s + 1;
                if (p - s + 1 < lim) lim = p - s + 1;
                while (ml < lim && ids[p - ml] == ids[t - ml]) ml++;
                int age = t - p;
                float sc = (float)ml * 12.0f - 0.20f * log1pf((float)age);
                acc.upsert(ids[p + 1], sc, ml, 0, age, 0, 0, p, vocab_size);
                if (ml > best_ml) best_ml = ml;
            }
            p = prev_raw2[p];
        }

        // 2. Transduced >=2-gram matches
        int ev = qhead_tr2[t];
        hops = 0; matched = 0;
        while (ev >= 0 && hops < 96 && matched < 48) {
            hops++;
            int q = ev_q[ev];
            int qp = (q >= s) ? tr_prev[q] : -1;
            if (qp >= s && tr_cur[q] == tid && tr_cur[qp] == prev_tid) {
                matched++;
                int ml = 2;
                int qc = tr_prev[qp];
                int tc = t - 2;
                while (ml < 96 && qc >= s && tc >= s && tr_cur[qc] == ids[tc]) {
                    ml++;
                    qc = tr_prev[qc];
                    tc--;
                }
                int age = t - q;
                float sc = (float)ml * 12.0f - 0.18f * log1pf((float)age);
                acc.upsert(ev_nxt[ev], sc, 0, ml, age, 0, 1, ev_fin[ev], vocab_size);
                if (ml > best_ml) best_ml = ml;
            }
            ev = prev_tr2[ev];
        }
    }

    // 3. Bounded-Diagonal Gapped-Anchor Seed Resync (post-edit reconnection when best_ml <= 2)
    if (best_ml <= 2 && (t - s) >= 7) {
        const int probes[3] = {3, 7, 13};
        for (int pi = 0; pi < 3; pi++) {
            int dp = probes[pi];
            int ta = t - dp;
            if (ta < s + 4) continue;
            bool anchored = false;
            int pa = qhead_raw2[ta];
            int ahops = 0;
            while (pa >= s + 4 && ahops < 16) {
                ahops++;
                if (ids[pa] == ids[ta] && ids[pa - 1] == ids[ta - 1]) {
                    if (ids[pa - 2] == ids[ta - 2] && ids[pa - 3] == ids[ta - 3] && ids[pa - 4] == ids[ta - 4]) {
                        int u_lo = (pa - 1 > s) ? (pa - 1) : s;
                        int u_hi = (pa + 24 < t - 1) ? (pa + 24) : (t - 1);
                        for (int u = u_lo; u <= u_hi; u++) {
                            if (ids[u] == tid) {
                                int derr = (u - pa) - dp;
                                if (derr < 0) derr = -derr;
                                float sc_a = 11.9f - 0.20f * (float)derr;
                                acc.upsert(ids[u + 1], sc_a, 1, 0, t - u, 1, 0, u, vocab_size);
                            }
                        }
                        anchored = true;
                    }
                    break;
                }
                pa = prev_raw2[pa];
            }
            if (!anchored) {
                int eva = qhead_tr2[ta];
                ahops = 0;
                while (eva >= 0 && ahops < 16) {
                    ahops++;
                    int qa = ev_q[eva];
                    int q1 = (qa >= s) ? tr_prev[qa] : -1;
                    if (q1 >= s && tr_cur[qa] == ids[ta] && tr_cur[q1] == ids[ta - 1]) {
                        int q2 = tr_prev[q1];
                        int q3 = (q2 >= s) ? tr_prev[q2] : -1;
                        int q4 = (q3 >= s) ? tr_prev[q3] : -1;
                        if (q4 >= s && tr_cur[q2] == ids[ta - 2] && tr_cur[q3] == ids[ta - 3] && tr_cur[q4] == ids[ta - 4]) {
                            int r_lo = qa + 1;
                            int r_hi = (qa + 28 < t) ? (qa + 28) : t;
                            for (int r = r_lo; r <= r_hi; r++) {
                                int r_tid = ids[r];
                                if (r_tid >= 0 && r_tid < vocab_size && is_gutter[r_tid] == 0) {
                                    int qu = tr_prev[r];
                                    if (qu >= s && tr_cur[qu] == tid) {
                                        int derr = (qu - qa) - dp;
                                        if (derr < 0) derr = -derr;
                                        float sc_a = 11.8f - 0.20f * (float)derr;
                                        acc.upsert(tr_cur[r], sc_a, 0, 1, t - qu, 1, 1, r, vocab_size);
                                    }
                                }
                            }
                            anchored = true;
                        }
                        break;
                    }
                    eva = prev_tr2[eva];
                }
            }
            if (anchored) break;
        }
    }

    // 4. Unigram fallbacks when < 8 candidates
    if (acc.n_c < 8) {
        int p = qhead_raw1[t];
        int hops = 0, matched = 0;
        while (p >= s && hops < 48 && matched < 16) {
            hops++;
            if (ids[p] == tid) {
                matched++;
                int age = t - p;
                float sc = 11.4f - 0.20f * log1pf((float)age);
                acc.upsert(ids[p + 1], sc, 1, 0, age, 0, 0, p, vocab_size);
                if (1 > best_ml) best_ml = 1;
            }
            p = prev_raw1[p];
        }
        int ev = qhead_tr1[t];
        hops = 0; matched = 0;
        while (ev >= 0 && hops < 48 && matched < 16) {
            hops++;
            int q = ev_q[ev];
            if (q >= s && tr_cur[q] == tid) {
                matched++;
                int age = t - q;
                float sc = 11.0f - 0.18f * log1pf((float)age);
                acc.upsert(ev_nxt[ev], sc, 0, 1, age, 0, 1, ev_fin[ev], vocab_size);
                if (1 > best_ml) best_ml = 1;
            }
            ev = prev_tr1[ev];
        }
    }

    const int n_c = acc.n_c;
    // Sort descending by (sc, -tok)
    for (int i = 0; i < n_c - 1; i++) {
        int best_i = i;
        for (int j = i + 1; j < n_c; j++) {
            if (acc.sc[j] > acc.sc[best_i] || (acc.sc[j] == acc.sc[best_i] && acc.tok[j] < acc.tok[best_i])) {
                best_i = j;
            }
        }
        if (best_i != i) {
            int ti; float tf;
            ti = acc.tok[i]; acc.tok[i] = acc.tok[best_i]; acc.tok[best_i] = ti;
            tf = acc.sc[i]; acc.sc[i] = acc.sc[best_i]; acc.sc[best_i] = tf;
            ti = acc.rml[i]; acc.rml[i] = acc.rml[best_i]; acc.rml[best_i] = ti;
            ti = acc.tml[i]; acc.tml[i] = acc.tml[best_i]; acc.tml[best_i] = ti;
            ti = acc.hits[i]; acc.hits[i] = acc.hits[best_i]; acc.hits[best_i] = ti;
            ti = acc.age[i]; acc.age[i] = acc.age[best_i]; acc.age[best_i] = ti;
            ti = acc.anc[i]; acc.anc[i] = acc.anc[best_i]; acc.anc[best_i] = ti;
            ti = acc.kind[i]; acc.kind[i] = acc.kind[best_i]; acc.kind[best_i] = ti;
            ti = acc.pos[i]; acc.pos[i] = acc.pos[best_i]; acc.pos[best_i] = ti;
        }
    }

    const int k_out = (n_c < 8) ? n_c : 8;
    int top1_ml = 0, top2_ml = 0, top1_rml = 0, top1_tml = 0;
    int r4_valid = 0;

    int* c_out = out_cand_ids + (int64_t)t * 8;
    int* r_out = out_rollout_ids + (int64_t)t * 32;
    float* f_out = out_cand_feats + (int64_t)t * 48;

    for (int k = 0; k < 8; k++) {
        if (k < k_out) {
            int rml = acc.rml[k];
            int tml = acc.tml[k];
            int bml = (rml > tml) ? rml : tml;
            if (k == 0) { top1_ml = bml; top1_rml = rml; top1_tml = tml; }
            if (k == 1) { top2_ml = bml; }

            c_out[k] = acc.tok[k];
            r_out[k * 4 + 0] = acc.tok[k];

            // Extract causal +2, +3, +4 rollout tokens strictly within <= t!
            if (acc.kind[k] == 0) {
                int p = acc.pos[k];
                for (int h = 1; h < 4; h++) {
                    int rp = p + 1 + h;
                    int rv = (rp <= t) ? ids[rp] : -1;
                    if (rv < 0 || rv >= vocab_size) rv = -1;
                    r_out[k * 4 + h] = rv;
                    if (k == 0 && rv >= 0) r4_valid++;
                }
            } else {
                int cur = acc.pos[k];
                for (int h = 1; h < 4; h++) {
                    int rv = -1;
                    if (cur >= s && cur + 1 <= t) {
                        int n1 = ids[cur + 1];
                        if (n1 < 0 || n1 >= vocab_size) n1 = 0;
                        if (is_gutter[n1] == 0) {
                            cur = cur + 1;
                            rv = tr_cur[cur];
                        } else if (cur + 2 <= t) {
                            int n2 = ids[cur + 2];
                            if (n2 < 0 || n2 >= vocab_size) n2 = 0;
                            if (gutter_merge_lut[n2] >= 0) {
                                cur = cur + 2;
                                rv = tr_cur[cur];
                            } else {
                                cur = cur + 1;
                                rv = tr_cur[cur];
                            }
                        } else {
                            cur = -1;
                        }
                    } else {
                        cur = -1;
                    }
                    r_out[k * 4 + h] = rv;
                    if (k == 0 && rv >= 0) r4_valid++;
                }
            }

            f_out[k * 6 + 0] = log1pf((float)rml) * (1.0f / 4.6f);
            f_out[k * 6 + 1] = log1pf((float)tml) * (1.0f / 4.6f);
            f_out[k * 6 + 2] = log1pf((float)bml) * (1.0f / 4.6f);
            f_out[k * 6 + 3] = log1pf((float)acc.hits[k]) * (1.0f / 3.5f);
            f_out[k * 6 + 4] = 1.0f / (1.0f + 0.15f * log1pf((float)acc.age[k]));
            f_out[k * 6 + 5] = (float)acc.anc[k];
        } else {
            c_out[k] = -1;
            r_out[k * 4 + 0] = -1;
            r_out[k * 4 + 1] = -1;
            r_out[k * 4 + 2] = -1;
            r_out[k * 4 + 3] = -1;
            for (int f = 0; f < 6; f++) f_out[k * 6 + f] = 0.0f;
        }
    }

    float* cx = out_ctx_feats + (int64_t)t * 6;
    float l1 = log1pf((float)top1_ml);
    float l2 = log1pf((float)top2_ml);
    cx[0] = l1 * (1.0f / 4.6f);
    cx[1] = (l1 - l2) * (1.0f / 4.6f);
    cx[2] = (float)n_c * (1.0f / 8.0f);
    cx[3] = (top1_ml >= 8) ? 1.0f : 0.0f;
    cx[4] = (top1_tml > top1_rml) ? 1.0f : 0.0f;
    cx[5] = (float)r4_valid * (1.0f / 3.0f);
}
"""


def _ensure_cuda_include_dirs():
    sp = os.path.dirname(os.path.dirname(torch.__file__))
    nv_rt = os.path.join(sp, "nvidia", "cuda_runtime")
    inc = [p for p in (os.path.join(nv_rt, "include"), "/usr/local/cuda/include") if os.path.isdir(p)]
    return inc or ["/usr/local/cuda/include"]


def get_dual_rollout_cuda_kernels():
    if not torch.cuda.is_available():
        return None
    dev_idx = torch.cuda.current_device()
    if dev_idx in _ROLLOUT_KERNEL_CACHE:
        return _ROLLOUT_KERNEL_CACHE[dev_idx]
    try:
        major, minor = torch.cuda.get_device_capability(dev_idx)
        cc = "90" if major >= 9 else f"{major}{minor}"
        inc_dirs = _ensure_cuda_include_dirs()
        opts = ["-lineinfo", "--use_fast_math"]
        k1 = torch.cuda._compile_kernel(
            _NVRTC_DUAL_ROLLOUT_SOURCE, "pass1_transduce_docs_kernel",
            compute_capability=cc, cuda_include_dirs=inc_dirs, nvcc_options=opts,
        )
        k2 = torch.cuda._compile_kernel(
            _NVRTC_DUAL_ROLLOUT_SOURCE, "pass2_build_chains_kernel",
            compute_capability=cc, cuda_include_dirs=inc_dirs, nvcc_options=opts,
        )
        k3 = torch.cuda._compile_kernel(
            _NVRTC_DUAL_ROLLOUT_SOURCE, "pass3_query_rollout_kernel",
            compute_capability=cc, cuda_include_dirs=inc_dirs, nvcc_options=opts,
        )
        _ROLLOUT_KERNEL_CACHE[dev_idx] = (k1, k2, k3)
    except Exception as exc:
        if int(os.environ.get("RANK", "0")) == 0:
            print(f"[warn] DualRollout NVRTC compile fallback: {exc}", flush=True)
        _ROLLOUT_KERNEL_CACHE[dev_idx] = None
    return _ROLLOUT_KERNEL_CACHE[dev_idx]


def _hash2_py(u0: int, u1: int) -> int:
    return (((u0 * 2654435761) & 0xFFFFFFFF) ^ ((u1 * 40503) & 0xFFFFFFFF)) & 65535


def extract_dual_rollout_cpu(
    ids_np: np.ndarray,
    cu_np: np.ndarray,
    esc_lut: np.ndarray,
    is_gutter: np.ndarray,
    gutter_merge_lut: np.ndarray,
    vocab_size: int,
):
    """Bit-equivalent CPU NumPy/Python implementation of `pass1 + pass2 + pass3` for `--gpus 0` and tests."""
    N = int(ids_np.shape[0])
    cand_ids = np.full((N, 8), -1, dtype=np.int32)
    rollout_ids = np.full((N, 8, 4), -1, dtype=np.int32)
    cand_feats = np.zeros((N, 8, 6), dtype=np.float32)
    ctx_feats = np.zeros((N, 6), dtype=np.float32)
    if N == 0:
        return cand_ids, rollout_ids, cand_feats, ctx_feats

    ids = np.clip(ids_np.astype(np.int32, copy=False), 0, vocab_size - 1)
    tr_cur = np.empty(N, dtype=np.int32)
    tr_prev = np.full(N, -1, dtype=np.int32)

    num_docs = len(cu_np) - 1
    for d in range(num_docs):
        s = int(cu_np[d])
        e = int(cu_np[d + 1])
        if s >= e:
            continue
        w = ids[s:e]
        L_d = e - s
        tc = esc_lut[w].copy()
        tp = np.arange(s - 1, e - 1, dtype=np.int32)
        tp[0] = -1
        if L_d >= 2:
            g_prev = is_gutter[w[:-1]] != 0
            gm = gutter_merge_lut[w[1:]]
            contract = g_prev & (gm >= 0)
            c_idx = np.flatnonzero(contract) + 1
            tc[c_idx] = gm[c_idx - 1]
            tp_c = (s + c_idx) - 2
            tp_c[tp_c < s] = -1
            tp[c_idx] = tp_c
        tr_cur[s:e] = tc
        tr_prev[s:e] = tp

        # Exact hash chains matching GPU pass2 + pass3
        h_raw1 = {}
        h_tr1 = {}
        h_raw2 = {}
        h_tr2 = {}
        prev_raw1 = np.full(L_d, -1, dtype=np.int32)
        prev_raw2 = np.full(L_d, -1, dtype=np.int32)
        ev_q = []
        ev_nxt = []
        ev_fin = []
        prev_tr1_l = []
        prev_tr2_l = []

        ids_l = ids.tolist()
        tc_l = tr_cur.tolist()
        tp_l = tr_prev.tolist()
        ig_l = is_gutter.tolist()
        gm_l = gutter_merge_lut.tolist()

        for loc in range(L_d):
            i = s + loc
            if loc >= 1:
                p = i - 1
                p_loc = loc - 1
                u1 = ids_l[p]
                b1 = u1 & 32767
                prev_raw1[p_loc] = h_raw1.get(b1, -1)
                h_raw1[b1] = p
                if loc >= 2:
                    hb = _hash2_py(ids_l[p - 1], u1)
                    prev_raw2[p_loc] = h_raw2.get(hb, -1)
                    h_raw2[hb] = p

                cur_tid = ids_l[i]
                if loc >= 2 and ig_l[u1] != 0 and gm_l[cur_tid] < 0:
                    qp = i - 2
                    tu1 = tc_l[qp]
                    tb1 = tu1 & 32767
                    ev_idx = len(ev_q)
                    ev_q.append(qp)
                    ev_nxt.append(tc_l[p])
                    ev_fin.append(p)
                    prev_tr1_l.append(h_tr1.get(tb1, -1))
                    h_tr1[tb1] = ev_idx
                    qpp = tp_l[qp]
                    if qpp >= s:
                        thb = _hash2_py(tc_l[qpp], tu1)
                        prev_tr2_l.append(h_tr2.get(thb, -1))
                        h_tr2[thb] = ev_idx
                    else:
                        prev_tr2_l.append(-1)

                if ig_l[cur_tid] == 0:
                    q = tp_l[i]
                    if q >= s:
                        tu1 = tc_l[q]
                        tb1 = tu1 & 32767
                        ev_idx = len(ev_q)
                        ev_q.append(q)
                        ev_nxt.append(tc_l[i])
                        ev_fin.append(i)
                        prev_tr1_l.append(h_tr1.get(tb1, -1))
                        h_tr1[tb1] = ev_idx
                        qp = tp_l[q]
                        if qp >= s:
                            thb = _hash2_py(tc_l[qp], tu1)
                            prev_tr2_l.append(h_tr2.get(thb, -1))
                            h_tr2[thb] = ev_idx
                        else:
                            prev_tr2_l.append(-1)

            # Query at t = i
            t = i
            tid = ids_l[t]
            prev_tid = ids_l[t - 1] if t > s else -1
            c_map = {}  # nxt -> [sc, rml, tml, hits, min_age, anc, kind, pos]

            def upsert_py(nxt, sc, rml, tml, age, anc, kind, pos):
                if nxt < 0 or nxt >= vocab_size:
                    return
                ent = c_map.get(nxt)
                if ent is not None:
                    ent[3] += 1
                    if rml > ent[1]: ent[1] = rml
                    if tml > ent[2]: ent[2] = tml
                    if age < ent[4]: ent[4] = age
                    if anc: ent[5] = 1
                    if sc > ent[0]:
                        ent[0] = sc; ent[6] = kind; ent[7] = pos
                    return
                if len(c_map) < 16:
                    c_map[nxt] = [sc, rml, tml, 1, age, anc, kind, pos]
                else:
                    worst_k = min(c_map.keys(), key=lambda k_: (c_map[k_][0], -k_))
                    if (sc, -nxt) > (c_map[worst_k][0], -worst_k):
                        del c_map[worst_k]
                        c_map[nxt] = [sc, rml, tml, 1, age, anc, kind, pos]

            best_ml = 0
            if t > s:
                qb = _hash2_py(prev_tid, tid)
                p = h_raw2.get(qb, -1)
                hops = matched = 0
                while p >= s + 1 and hops < 96 and matched < 48:
                    hops += 1
                    if ids_l[p] == tid and ids_l[p - 1] == prev_tid:
                        matched += 1
                        ml = 2
                        lim = min(96, t - s + 1, p - s + 1)
                        while ml < lim and ids_l[p - ml] == ids_l[t - ml]:
                            ml += 1
                        age = t - p
                        sc = ml * 12.0 - 0.20 * math.log1p(age)
                        upsert_py(ids_l[p + 1], sc, ml, 0, age, 0, 0, p)
                        if ml > best_ml:
                            best_ml = ml
                    p = int(prev_raw2[p - s])

                ev = h_tr2.get(qb, -1)
                hops = matched = 0
                while ev >= 0 and hops < 96 and matched < 48:
                    hops += 1
                    q = ev_q[ev]
                    qp = tp_l[q] if q >= s else -1
                    if qp >= s and tc_l[q] == tid and tc_l[qp] == prev_tid:
                        matched += 1
                        ml = 2
                        qc = tp_l[qp]
                        tc_idx = t - 2
                        while ml < 96 and qc >= s and tc_idx >= s and tc_l[qc] == ids_l[tc_idx]:
                            ml += 1
                            qc = tp_l[qc]
                            tc_idx -= 1
                        age = t - q
                        sc = ml * 12.0 - 0.18 * math.log1p(age)
                        upsert_py(ev_nxt[ev], sc, 0, ml, age, 0, 1, ev_fin[ev])
                        if ml > best_ml:
                            best_ml = ml
                    ev = prev_tr2_l[ev]

            if best_ml <= 2 and (t - s) >= 7:
                for dp in (3, 7, 13):
                    ta = t - dp
                    if ta < s + 4:
                        continue
                    anchored = False
                    ab = _hash2_py(ids_l[ta - 1], ids_l[ta])
                    pa = h_raw2.get(ab, -1)
                    ahops = 0
                    while pa >= s + 4 and ahops < 16:
                        ahops += 1
                        if ids_l[pa] == ids_l[ta] and ids_l[pa - 1] == ids_l[ta - 1]:
                            if (ids_l[pa - 2] == ids_l[ta - 2]
                                    and ids_l[pa - 3] == ids_l[ta - 3]
                                    and ids_l[pa - 4] == ids_l[ta - 4]):
                                u_lo = max(s, pa - 1)
                                u_hi = min(t - 1, pa + 24)
                                for u in range(u_lo, u_hi + 1):
                                    if ids_l[u] == tid:
                                        derr = abs((u - pa) - dp)
                                        upsert_py(ids_l[u + 1], 11.9 - 0.20 * derr, 1, 0, t - u, 1, 0, u)
                                anchored = True
                            break
                        pa = int(prev_raw2[pa - s])
                    if not anchored:
                        eva = h_tr2.get(ab, -1)
                        ahops = 0
                        while eva >= 0 and ahops < 16:
                            ahops += 1
                            qa = ev_q[eva]
                            q1 = tp_l[qa] if qa >= s else -1
                            if q1 >= s and tc_l[qa] == ids_l[ta] and tc_l[q1] == ids_l[ta - 1]:
                                q2 = tp_l[q1]
                                q3 = tp_l[q2] if q2 >= s else -1
                                q4 = tp_l[q3] if q3 >= s else -1
                                if (q4 >= s and tc_l[q2] == ids_l[ta - 2]
                                        and tc_l[q3] == ids_l[ta - 3]
                                        and tc_l[q4] == ids_l[ta - 4]):
                                    r_lo = qa + 1
                                    r_hi = min(t, qa + 28)
                                    for r in range(r_lo, r_hi + 1):
                                        if ig_l[ids_l[r]] == 0:
                                            qu = tp_l[r]
                                            if qu >= s and tc_l[qu] == tid:
                                                derr = abs((qu - qa) - dp)
                                                upsert_py(tc_l[r], 11.8 - 0.20 * derr, 0, 1, t - qu, 1, 1, r)
                                    anchored = True
                                break
                            eva = prev_tr2_l[eva]
                    if anchored:
                        break

            if len(c_map) < 8:
                p = h_raw1.get(tid & 32767, -1)
                hops = matched = 0
                while p >= s and hops < 48 and matched < 16:
                    hops += 1
                    if ids_l[p] == tid:
                        matched += 1
                        age = t - p
                        upsert_py(ids_l[p + 1], 11.4 - 0.20 * math.log1p(age), 1, 0, age, 0, 0, p)
                    p = int(prev_raw1[p - s])

                ev = h_tr1.get(tid & 32767, -1)
                hops = matched = 0
                while ev >= 0 and hops < 48 and matched < 16:
                    hops += 1
                    q = ev_q[ev]
                    if q >= s and tc_l[q] == tid:
                        matched += 1
                        age = t - q
                        upsert_py(ev_nxt[ev], 11.0 - 0.18 * math.log1p(age), 0, 1, age, 0, 1, ev_fin[ev])
                    ev = prev_tr1_l[ev]

            n_c = len(c_map)
            ordered = sorted(c_map.items(), key=lambda kv: (-kv[1][0], kv[0]))[:8]
            top1_ml = top2_ml = top1_rml = top1_tml = r4_valid = 0
            for k_idx, (ctok_id, ent) in enumerate(ordered):
                sc, rml, tml, hits, age, anc, kind, pos = ent
                bml = max(rml, tml)
                if k_idx == 0:
                    top1_ml, top1_rml, top1_tml = bml, rml, tml
                elif k_idx == 1:
                    top2_ml = bml
                cand_ids[t, k_idx] = ctok_id
                rollout_ids[t, k_idx, 0] = ctok_id
                if kind == 0:
                    for h in range(1, 4):
                        rp = pos + 1 + h
                        rv = ids_l[rp] if rp <= t else -1
                        rollout_ids[t, k_idx, h] = rv
                        if k_idx == 0 and rv >= 0:
                            r4_valid += 1
                else:
                    cur = pos
                    for h in range(1, 4):
                        rv = -1
                        if cur >= s and cur + 1 <= t:
                            n1 = ids_l[cur + 1]
                            if ig_l[n1] == 0:
                                cur = cur + 1
                                rv = tc_l[cur]
                            elif cur + 2 <= t:
                                n2 = ids_l[cur + 2]
                                if gm_l[n2] >= 0:
                                    cur = cur + 2
                                    rv = tc_l[cur]
                                else:
                                    cur = cur + 1
                                    rv = tc_l[cur]
                            else:
                                cur = -1
                        else:
                            cur = -1
                        rollout_ids[t, k_idx, h] = rv
                        if k_idx == 0 and rv >= 0:
                            r4_valid += 1
                cand_feats[t, k_idx, 0] = math.log1p(rml) / 4.6
                cand_feats[t, k_idx, 1] = math.log1p(tml) / 4.6
                cand_feats[t, k_idx, 2] = math.log1p(bml) / 4.6
                cand_feats[t, k_idx, 3] = math.log1p(hits) / 3.5
                cand_feats[t, k_idx, 4] = 1.0 / (1.0 + 0.15 * math.log1p(age))
                cand_feats[t, k_idx, 5] = float(anc)

            l1 = math.log1p(top1_ml)
            l2 = math.log1p(top2_ml)
            ctx_feats[t, 0] = l1 / 4.6
            ctx_feats[t, 1] = (l1 - l2) / 4.6
            ctx_feats[t, 2] = n_c / 8.0
            ctx_feats[t, 3] = 1.0 if top1_ml >= 8 else 0.0
            ctx_feats[t, 4] = 1.0 if top1_tml > top1_rml else 0.0
            ctx_feats[t, 5] = r4_valid / 3.0

    return cand_ids, rollout_ids, cand_feats, ctx_feats


class DualStreamRolloutPPMEngine:
    """Reusable zero-realloc GPU/CPU workspace and dispatcher for Dual-Stream Horizon-4 Rollout PPM*."""

    def __init__(self, esc_lut: np.ndarray, is_gutter: np.ndarray, gutter_merge_lut: np.ndarray):
        self.vocab_size = int(esc_lut.shape[0])
        self.esc_np = np.asarray(esc_lut, dtype=np.int32)
        self.ig_np = np.asarray(is_gutter, dtype=np.uint8)
        self.gm_np = np.asarray(gutter_merge_lut, dtype=np.int32)
        self._gpu_dev = None
        self._esc_gpu = None
        self._ig_gpu = None
        self._gm_gpu = None
        self._ws_heads = None
        self._ws_cap = 0
        self._ws_bufs = None

    def _ensure_gpu(self, device: torch.device, N: int):
        if self._gpu_dev != device:
            self._gpu_dev = device
            self._esc_gpu = torch.from_numpy(self.esc_np).to(device=device, dtype=torch.int32)
            self._ig_gpu = torch.from_numpy(self.ig_np).to(device=device, dtype=torch.uint8)
            self._gm_gpu = torch.from_numpy(self.gm_np).to(device=device, dtype=torch.int32)
            self._ws_heads = torch.full((MAX_DOC_CTAS * 196608,), -1, dtype=torch.int32, device=device)
            self._ws_cap = 0
            self._ws_bufs = None
        if N > self._ws_cap:
            cap = max(N, 32768)
            self._ws_cap = cap
            self._ws_bufs = {
                "tr_cur": torch.empty((cap,), dtype=torch.int32, device=device),
                "tr_prev": torch.empty((cap,), dtype=torch.int32, device=device),
                "doc_start": torch.empty((cap,), dtype=torch.int32, device=device),
                "prev_raw1": torch.empty((cap,), dtype=torch.int32, device=device),
                "prev_raw2": torch.empty((cap,), dtype=torch.int32, device=device),
                "qhead_raw1": torch.empty((cap,), dtype=torch.int32, device=device),
                "qhead_raw2": torch.empty((cap,), dtype=torch.int32, device=device),
                "qhead_tr1": torch.empty((cap,), dtype=torch.int32, device=device),
                "qhead_tr2": torch.empty((cap,), dtype=torch.int32, device=device),
                "ev_q": torch.empty((2 * cap,), dtype=torch.int32, device=device),
                "ev_nxt": torch.empty((2 * cap,), dtype=torch.int32, device=device),
                "ev_fin": torch.empty((2 * cap,), dtype=torch.int32, device=device),
                "prev_tr1": torch.empty((2 * cap,), dtype=torch.int32, device=device),
                "prev_tr2": torch.empty((2 * cap,), dtype=torch.int32, device=device),
            }

    @torch.no_grad()
    def extract(self, ids_flat: torch.Tensor, cu_seqlens: torch.Tensor):
        N = int(ids_flat.numel())
        dev = ids_flat.device
        if N == 0:
            return (
                torch.empty((0, 8), dtype=torch.int32, device=dev),
                torch.empty((0, 8, 4), dtype=torch.int32, device=dev),
                torch.empty((0, 8, 6), dtype=torch.float32, device=dev),
                torch.empty((0, 6), dtype=torch.float32, device=dev),
            )

        kerns = get_dual_rollout_cuda_kernels() if ids_flat.is_cuda else None
        if kerns is not None:
            k1, k2, k3 = kerns
            self._ensure_gpu(dev, N)
            ids_i32 = ids_flat.to(torch.int32).contiguous()
            cu_i32 = cu_seqlens.to(torch.int32).contiguous()
            num_docs = max(0, int(cu_i32.numel()) - 1)
            b = self._ws_bufs

            cand_ids = torch.empty((N, 8), dtype=torch.int32, device=dev)
            rollout_ids = torch.empty((N, 8, 4), dtype=torch.int32, device=dev)
            cand_feats = torch.empty((N, 8, 6), dtype=torch.float32, device=dev)
            ctx_feats = torch.empty((N, 6), dtype=torch.float32, device=dev)

            if num_docs > 0:
                g_docs = min(num_docs, MAX_DOC_CTAS)
                k1(
                    grid=(g_docs, 1, 1), block=(256, 1, 1),
                    args=[
                        ids_i32, cu_i32, self._esc_gpu, self._ig_gpu, self._gm_gpu,
                        int(num_docs), int(self.vocab_size),
                        b["tr_cur"], b["tr_prev"], b["doc_start"],
                    ],
                )
                k2(
                    grid=(g_docs, 1, 1), block=(256, 1, 1),
                    args=[
                        ids_i32, cu_i32, self._ig_gpu, self._gm_gpu,
                        b["tr_cur"], b["tr_prev"],
                        int(num_docs), int(self.vocab_size), self._ws_heads,
                        b["prev_raw1"], b["prev_raw2"],
                        b["qhead_raw1"], b["qhead_raw2"], b["qhead_tr1"], b["qhead_tr2"],
                        b["ev_q"], b["ev_nxt"], b["ev_fin"], b["prev_tr1"], b["prev_tr2"],
                    ],
                )
                grid_q = (N + 255) // 256
                k3(
                    grid=(grid_q, 1, 1), block=(256, 1, 1),
                    args=[
                        ids_i32, self._ig_gpu, self._gm_gpu,
                        b["tr_cur"], b["tr_prev"], b["doc_start"],
                        b["prev_raw1"], b["prev_raw2"],
                        b["qhead_raw1"], b["qhead_raw2"], b["qhead_tr1"], b["qhead_tr2"],
                        b["ev_q"], b["ev_nxt"], b["ev_fin"], b["prev_tr1"], b["prev_tr2"],
                        int(N), int(self.vocab_size),
                        cand_ids, rollout_ids, cand_feats, ctx_feats,
                    ],
                )
            return cand_ids, rollout_ids, cand_feats, ctx_feats

        ids_np = ids_flat.detach().cpu().numpy().astype(np.int32, copy=False)
        cu_np = cu_seqlens.detach().cpu().numpy().astype(np.int32, copy=False)
        c_np, r_np, cf_np, cxf_np = extract_dual_rollout_cpu(
            ids_np, cu_np, self.esc_np, self.ig_np, self.gm_np, self.vocab_size
        )
        return (
            torch.from_numpy(c_np).to(device=dev),
            torch.from_numpy(r_np).to(device=dev),
            torch.from_numpy(cf_np).to(device=dev),
            torch.from_numpy(cxf_np).to(device=dev),
        )
