"""Group B Data-Efficiency Shared-Memory Engines (`B-RepoCPE` & `B-TokenSelfRHO`).

1. `SharedRepoCPE` (`B-RepoCPE`):
   Lock-free 128 MiB `/dev/shm` 2-table (`same_cnt` + `repo_dist`) causal 12-token prefix exposure tracker.
   - Strictly causal: hashes `(x_{t-11}, ..., x_t)` and NEVER target `y_t = x_{t+1}`, preserving exact
     conditional Bayes optimality `q*(y | x_{<=t}) = P(y | x_{<=t})` without flattening output distributions.
   - Decouples intra-repo multi-session boilerplate (`same_cnt`, hashed with `(prefix, repo_id)`) from
     cross-repo ubiquity (`repo_dist`, incremented atomically iff `same_cnt` transitions `0 -> 1`).
   - Two-pass per-window query-then-dedup-update so repeats inside the same 32K session never self-damp.

2. `SharedTokenSelfRHO` (`B-TokenSelfRHO`):
   Shared `/dev/shm` `uint8[total_toks]` Pass-1 per-token NLL table (`0.05`-nat resolution, `255 = unseen`)
   consumed directly inside the SM90 396-CTA BF16 SMEM Cross-Entropy kernel (`cuda_kernels.py`).
"""
import ctypes
import math
import os
import shutil
import subprocess
import tempfile
import numpy as np

CPE_LOG2_BUCKETS = 25
CPE_BUCKETS = 1 << CPE_LOG2_BUCKETS  # 33,554,432
CPE_MASK = CPE_BUCKETS - 1
CPE_PREFIX_LEN = 12  # strictly causal x_{t-11..t}

_CPE_C_SOURCE = r"""
#include <stdint.h>
#include <math.h>

#define CPE_MASK 0x1FFFFFFULL
#define DEDUP_SIZE 65536U
#define DEDUP_MASK 65535U

static inline uint64_t hash_prefix12(const uint16_t* p) {
    uint64_t w0 = ((uint64_t)p[0]) | (((uint64_t)p[1]) << 16) | (((uint64_t)p[2]) << 32) | (((uint64_t)p[3]) << 48);
    uint64_t w1 = ((uint64_t)p[4]) | (((uint64_t)p[5]) << 16) | (((uint64_t)p[6]) << 32) | (((uint64_t)p[7]) << 48);
    uint64_t w2 = ((uint64_t)p[8]) | (((uint64_t)p[9]) << 16) | (((uint64_t)p[10]) << 32) | (((uint64_t)p[11]) << 48);
    uint64_t h = w0 * 0xBF58476D1CE4E5B9ULL;
    h ^= (h >> 31);
    h = (h ^ w1) * 0x94D049BB133111EBULL;
    h ^= (h >> 31);
    h = (h ^ w2) * 0x9E3779B97F4A7C15ULL;
    h ^= (h >> 30);
    h *= 0xBF58476D1CE4E5B9ULL;
    h ^= (h >> 27);
    return h;
}

static inline uint32_t mix_same_bucket(uint64_t h, uint32_t rid) {
    uint64_t hs = h ^ (((uint64_t)(rid + 1U)) * 0x9E3779B97F4A7C15ULL);
    hs ^= (hs >> 30);
    hs *= 0xBF58476D1CE4E5B9ULL;
    hs ^= (hs >> 27);
    return (uint32_t)(hs & CPE_MASK);
}

void cpe_query_and_update(
    uint16_t* __restrict__ same_cnt,
    uint16_t* __restrict__ repo_dist,
    const uint16_t* __restrict__ win_ids,
    const uint8_t* __restrict__ tgt_cats,
    const uint8_t* __restrict__ elig,
    int32_t T_pred,
    const int32_t* __restrict__ seg_starts,
    const int32_t* __restrict__ seg_ends,
    const int32_t* __restrict__ seg_rids,
    int32_t n_segs,
    float kappa_same,
    float alpha_same,
    int32_t r0,
    float kappa_cross,
    float alpha_cross,
    float floor_copy,
    float floor_synth,
    float floor_ctx,
    int32_t do_update,
    float* __restrict__ out_mult
) {
    for (int32_t i = 0; i < T_pred; i++) {
        out_mult[i] = 1.0f;
    }

    // Stack-allocated open-addressed table for intra-window (b_same, b_cross) deduplication
    uint64_t dedup_tbl[DEDUP_SIZE];
    if (do_update) {
        for (uint32_t i = 0; i < DEDUP_SIZE; i++) {
            dedup_tbl[i] = 0xFFFFFFFFFFFFFFFFULL;
        }
    }

    const float inv_ks = 1.0f / fmaxf(kappa_same, 1e-6f);
    const float inv_kc = 1.0f / fmaxf(kappa_cross, 1e-6f);

    // Pass A: Strictly causal query + collect unique (b_same, b_cross) pairs for Pass B
    for (int32_t s = 0; s < n_segs; s++) {
        int32_t s_lo = seg_starts[s];
        int32_t s_hi = seg_ends[s];
        int32_t rid_s = seg_rids[s];
        if (rid_s < 0 || s_hi - s_lo <= 12) continue;
        uint32_t rid = (uint32_t)rid_s;
        int32_t t_start = s_lo + 11;
        int32_t t_end = (s_hi - 1 < T_pred) ? (s_hi - 1) : T_pred;
        for (int32_t t = t_start; t < t_end; t++) {
            if (!elig[t]) continue;
            uint64_t h = hash_prefix12(&win_ids[t - 11]);
            uint32_t b_cross = (uint32_t)(h & CPE_MASK);
            uint32_t b_same = mix_same_bucket(h, rid);

            uint16_t c_same = __atomic_load_n(&same_cnt[b_same], __ATOMIC_RELAXED);
            uint16_t r_dist = __atomic_load_n(&repo_dist[b_cross], __ATOMIC_RELAXED);

            float f_same = (c_same == 0) ? 1.0f : powf(1.0f + (float)c_same * inv_ks, -alpha_same);
            float r_exc = ((int32_t)r_dist > r0) ? (float)((int32_t)r_dist - r0) : 0.0f;
            float f_cross = (r_exc <= 0.0f) ? 1.0f : powf(1.0f + r_exc * inv_kc, -alpha_cross);

            uint8_t cat = tgt_cats[t];
            float fl = (cat == 7) ? floor_copy : ((cat == 6) ? floor_synth : floor_ctx);
            float m = f_same * f_cross;
            out_mult[t] = (m > fl) ? m : fl;

            if (do_update) {
                uint64_t packed = (((uint64_t)b_same) << 32) | ((uint64_t)b_cross);
                uint32_t slot = ((b_same * 2654435761U) ^ b_cross) & DEDUP_MASK;
                while (1) {
                    uint64_t cur = dedup_tbl[slot];
                    if (cur == packed) break;
                    if (cur == 0xFFFFFFFFFFFFFFFFULL) {
                        dedup_tbl[slot] = packed;
                        break;
                    }
                    slot = (slot + 1U) & DEDUP_MASK;
                }
            }
        }
    }

    if (!do_update) return;

    // Pass B: Lock-free saturated CAS updates across all unique prefixes in this window
    for (uint32_t slot = 0; slot < DEDUP_SIZE; slot++) {
        uint64_t packed = dedup_tbl[slot];
        if (packed == 0xFFFFFFFFFFFFFFFFULL) continue;
        uint32_t b_same = (uint32_t)(packed >> 32);
        uint32_t b_cross = (uint32_t)(packed & 0xFFFFFFFFULL);

        uint16_t prev = __atomic_load_n(&same_cnt[b_same], __ATOMIC_RELAXED);
        while (prev < 65534U) {
            if (__atomic_compare_exchange_n(
                &same_cnt[b_same], &prev, (uint16_t)(prev + 1U),
                1, __ATOMIC_RELAXED, __ATOMIC_RELAXED
            )) {
                if (prev == 0U) {
                    uint16_t rprev = __atomic_load_n(&repo_dist[b_cross], __ATOMIC_RELAXED);
                    while (rprev < 65534U) {
                        if (__atomic_compare_exchange_n(
                            &repo_dist[b_cross], &rprev, (uint16_t)(rprev + 1U),
                            1, __ATOMIC_RELAXED, __ATOMIC_RELAXED
                        )) {
                            break;
                        }
                    }
                }
                break;
            }
        }
    }
}
"""

_CPE_LIB_CACHE = False


def _get_cpe_clib():
    global _CPE_LIB_CACHE
    if _CPE_LIB_CACHE is not False:
        return _CPE_LIB_CACHE
    so_path = f"/tmp/nanotb_repocpe_v1_{os.getuid()}.so"
    if not os.path.isfile(so_path):
        fd, tmp_so = tempfile.mkstemp(prefix="nanotb_cpe_", suffix=".so", dir="/tmp")
        os.close(fd)
        try:
            res = subprocess.run(
                ["gcc", "-O3", "-shared", "-fPIC", "-x", "c", "-", "-lm", "-o", tmp_so],
                input=_CPE_C_SOURCE.encode("utf-8"),
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                timeout=20,
                check=False,
            )
            if res.returncode == 0 and os.path.isfile(tmp_so):
                os.replace(tmp_so, so_path)
            else:
                if os.path.exists(tmp_so):
                    os.unlink(tmp_so)
                _CPE_LIB_CACHE = None
                return None
        except Exception:
            if os.path.exists(tmp_so):
                try:
                    os.unlink(tmp_so)
                except OSError:
                    pass
            _CPE_LIB_CACHE = None
            return None
    try:
        lib = ctypes.CDLL(so_path)
        fn = lib.cpe_query_and_update
        fn.argtypes = [
            ctypes.c_void_p,  # same_cnt
            ctypes.c_void_p,  # repo_dist
            ctypes.c_void_p,  # win_ids (uint16*)
            ctypes.c_void_p,  # tgt_cats (uint8*)
            ctypes.c_void_p,  # elig (uint8*)
            ctypes.c_int32,   # T_pred
            ctypes.c_void_p,  # seg_starts (int32*)
            ctypes.c_void_p,  # seg_ends (int32*)
            ctypes.c_void_p,  # seg_rids (int32*)
            ctypes.c_int32,   # n_segs
            ctypes.c_float,   # kappa_same
            ctypes.c_float,   # alpha_same
            ctypes.c_int32,   # r0
            ctypes.c_float,   # kappa_cross
            ctypes.c_float,   # alpha_cross
            ctypes.c_float,   # floor_copy
            ctypes.c_float,   # floor_synth
            ctypes.c_float,   # floor_ctx
            ctypes.c_int32,   # do_update
            ctypes.c_void_p,  # out_mult (float*)
        ]
        fn.restype = None
        _CPE_LIB_CACHE = lib
    except Exception:
        _CPE_LIB_CACHE = None
    return _CPE_LIB_CACHE


def _numpy_hash_prefix12_contig(seg_u16: np.ndarray) -> np.ndarray:
    """Fast L1-resident contiguous 12-gram SplitMix64 hash matching `hash_prefix12` in C.

    Given `seg_u16` of length `L >= 12`, returns `uint64[L - 11]` where entry `k`
    hashes `seg_u16[k : k + 12]`.
    """
    n = len(seg_u16) - 11
    u64 = seg_u16.astype(np.uint64)
    w0 = u64[0:n] | (u64[1:n + 1] << np.uint64(16)) | (u64[2:n + 2] << np.uint64(32)) | (u64[3:n + 3] << np.uint64(48))
    w1 = u64[4:n + 4] | (u64[5:n + 5] << np.uint64(16)) | (u64[6:n + 6] << np.uint64(32)) | (u64[7:n + 7] << np.uint64(48))
    w2 = u64[8:n + 8] | (u64[9:n + 9] << np.uint64(16)) | (u64[10:n + 10] << np.uint64(32)) | (u64[11:n + 11] << np.uint64(48))
    with np.errstate(over="ignore"):
        h = w0 * np.uint64(0xBF58476D1CE4E5B9)
        h ^= h >> np.uint64(31)
        h = (h ^ w1) * np.uint64(0x94D049BB133111EB)
        h ^= h >> np.uint64(31)
        h = (h ^ w2) * np.uint64(0x9E3779B97F4A7C15)
        h ^= h >> np.uint64(30)
        h *= np.uint64(0xBF58476D1CE4E5B9)
        h ^= h >> np.uint64(27)
    return h


def _numpy_mix_same(h: np.ndarray, rid: int) -> np.ndarray:
    with np.errstate(over="ignore"):
        hs = h ^ (np.uint64((int(rid) + 1) & 0xFFFFFFFF) * np.uint64(0x9E3779B97F4A7C15))
        hs ^= hs >> np.uint64(30)
        hs *= np.uint64(0xBF58476D1CE4E5B9)
        hs ^= hs >> np.uint64(27)
    return (hs & np.uint64(CPE_MASK)).astype(np.uint32)


def numpy_cpe_query_and_update(
    same_cnt: np.ndarray,
    repo_dist: np.ndarray,
    win_ids: np.ndarray,
    tgt_cats: np.ndarray,
    elig: np.ndarray,
    T_pred: int,
    seg_starts: np.ndarray,
    seg_ends: np.ndarray,
    seg_rids: np.ndarray,
    lut_same: np.ndarray,
    lut_cross: np.ndarray,
    lut_floor: np.ndarray,
    do_update: bool = True,
    out: np.ndarray = None,
) -> np.ndarray:
    """100% vectorized L2-LUT pure-NumPy implementation matching `cpe_query_and_update` (~2.5 ms / 32K)."""
    if out is None:
        out = np.ones(T_pred, dtype=np.float32)
    else:
        out[:T_pred] = 1.0
    win_u16 = np.asarray(win_ids, dtype=np.uint16)
    elig_b = np.asarray(elig[:T_pred], dtype=bool)
    cats_u8 = np.asarray(tgt_cats[:T_pred], dtype=np.uint8)
    packed_list = []

    for s in range(len(seg_starts)):
        s_lo = int(seg_starts[s])
        s_hi = int(seg_ends[s])
        rid = int(seg_rids[s])
        if rid < 0 or s_hi - s_lo <= 12:
            continue
        t_lo = s_lo + 11
        t_hi = min(s_hi - 1, T_pred)
        if t_hi <= t_lo:
            continue
        h_all = _numpy_hash_prefix12_contig(win_u16[s_lo:t_hi])
        el_sl = elig_b[t_lo:t_hi]
        all_elig = bool(el_sl.all())
        if not all_elig:
            if not el_sl.any():
                continue
            h = h_all[el_sl]
            cat_p = cats_u8[t_lo:t_hi][el_sl]
        else:
            h = h_all
            cat_p = cats_u8[t_lo:t_hi]

        b_cross = (h & np.uint64(CPE_MASK)).astype(np.uint32)
        b_same = _numpy_mix_same(h, rid)

        vals = np.maximum(lut_floor[cat_p], lut_same[same_cnt[b_same]] * lut_cross[repo_dist[b_cross]])
        if all_elig:
            out[t_lo:t_hi] = vals
        else:
            out[t_lo:t_hi][el_sl] = vals

        if do_update:
            packed_list.append((b_same.astype(np.uint64) << np.uint64(32)) | b_cross.astype(np.uint64))

    if do_update and packed_list:
        pk = packed_list[0] if len(packed_list) == 1 else np.concatenate(packed_list)
        if len(pk) > 0:
            pk.sort()
            keep = np.empty(len(pk), dtype=bool)
            keep[0] = True
            keep[1:] = (pk[1:] >> np.uint64(32)) != (pk[:-1] >> np.uint64(32))
            uniq = pk[keep]
            bs_u = (uniq >> np.uint64(32)).astype(np.uint32)
            bc_u = (uniq & np.uint64(0xFFFFFFFF)).astype(np.uint32)
            prev = same_cnt[bs_u]
            inc_s = prev < 65534
            if inc_s.any():
                same_cnt[bs_u[inc_s]] = prev[inc_s] + np.uint16(1)
            is_first = prev == 0
            if is_first.any():
                bc_first = bc_u[is_first]
                if len(bc_first) == 1:
                    rp = int(repo_dist[bc_first[0]])
                    if rp < 65534:
                        repo_dist[bc_first[0]] = rp + 1
                else:
                    bc_first.sort()
                    edges = np.flatnonzero(np.concatenate(([True], bc_first[1:] != bc_first[:-1], [True])))
                    bc_uniq = bc_first[edges[:-1]]
                    cnt_first = np.diff(edges).astype(np.int32)
                    rp = repo_dist[bc_uniq].astype(np.int32)
                    repo_dist[bc_uniq] = np.minimum(65534, rp + cnt_first).astype(np.uint16)
    return out


class SharedRepoCPE:
    """128 MiB `/dev/shm` lock-free 2-table `(same_cnt, repo_dist)` causal prefix exposure engine."""

    def __init__(
        self,
        shm_path: str,
        create_zero: bool,
        barrier_fn=None,
        kappa_same: float = 2.0,
        alpha_same: float = 0.50,
        r0: int = 3,
        kappa_cross: float = 24.0,
        alpha_cross: float = 0.30,
        floor_copy: float = 0.85,
        floor_synth: float = 0.25,
        floor_ctx: float = 0.10,
        num_buckets: int = CPE_BUCKETS,
    ):
        self.shm_path = shm_path
        self.num_buckets = int(num_buckets)
        self.use_clib = (self.num_buckets == CPE_BUCKETS) and (_get_cpe_clib() is not None)
        self.clib = _get_cpe_clib() if self.use_clib else None
        self.kappa_same = float(kappa_same)
        self.alpha_same = float(alpha_same)
        self.r0 = int(r0)
        self.kappa_cross = float(kappa_cross)
        self.alpha_cross = float(alpha_cross)
        self.floor_copy = float(floor_copy)
        self.floor_synth = float(floor_synth)
        self.floor_ctx = float(floor_ctx)
        idx_f = np.arange(65536, dtype=np.float32)
        self.lut_same = np.power(1.0 + idx_f / max(self.kappa_same, 1e-6), -self.alpha_same).astype(np.float32)
        r_exc = np.maximum(0.0, idx_f - float(self.r0)).astype(np.float32)
        self.lut_cross = np.power(1.0 + r_exc / max(self.kappa_cross, 1e-6), -self.alpha_cross).astype(np.float32)
        self.lut_floor = np.full(16, self.floor_ctx, dtype=np.float32)
        self.lut_floor[6] = self.floor_synth
        self.lut_floor[7] = self.floor_copy

        total_bytes = 2 * self.num_buckets * 2  # 2 * uint16[N] = 128 MiB
        if create_zero:
            os.makedirs(os.path.dirname(shm_path) or "/tmp", exist_ok=True)
            with open(shm_path, "wb") as f:
                f.truncate(total_bytes)
        if barrier_fn is not None:
            barrier_fn()

        self._raw = np.memmap(shm_path, dtype=np.uint16, mode="r+", shape=(2, self.num_buckets))
        self.same_cnt = self._raw[0]
        self.repo_dist = self._raw[1]

    def query_and_update_window(
        self,
        win_ids_u16: np.ndarray,
        tgt_cats_u8: np.ndarray,
        elig_u8: np.ndarray,
        seg_starts_i32: np.ndarray,
        seg_ends_i32: np.ndarray,
        seg_rids_i32: np.ndarray,
        do_update: bool = True,
        out_mult_f32: np.ndarray = None,
    ) -> np.ndarray:
        T_pred = int(len(tgt_cats_u8))
        if out_mult_f32 is None:
            out_mult_f32 = np.ones(T_pred, dtype=np.float32)
        n_segs = int(len(seg_starts_i32))
        if n_segs == 0 or T_pred <= 12:
            out_mult_f32.fill(1.0)
            return out_mult_f32

        if self.clib is not None:
            w_c = np.ascontiguousarray(win_ids_u16, dtype=np.uint16)
            cat_c = np.ascontiguousarray(tgt_cats_u8, dtype=np.uint8)
            el_c = np.ascontiguousarray(elig_u8, dtype=np.uint8)
            ss_c = np.ascontiguousarray(seg_starts_i32, dtype=np.int32)
            se_c = np.ascontiguousarray(seg_ends_i32, dtype=np.int32)
            sr_c = np.ascontiguousarray(seg_rids_i32, dtype=np.int32)
            self.clib.cpe_query_and_update(
                self.same_cnt.ctypes.data,
                self.repo_dist.ctypes.data,
                w_c.ctypes.data,
                cat_c.ctypes.data,
                el_c.ctypes.data,
                ctypes.c_int32(T_pred),
                ss_c.ctypes.data,
                se_c.ctypes.data,
                sr_c.ctypes.data,
                ctypes.c_int32(n_segs),
                ctypes.c_float(self.kappa_same),
                ctypes.c_float(self.alpha_same),
                ctypes.c_int32(self.r0),
                ctypes.c_float(self.kappa_cross),
                ctypes.c_float(self.alpha_cross),
                ctypes.c_float(self.floor_copy),
                ctypes.c_float(self.floor_synth),
                ctypes.c_float(self.floor_ctx),
                ctypes.c_int32(1 if do_update else 0),
                out_mult_f32.ctypes.data,
            )
            return out_mult_f32

        return numpy_cpe_query_and_update(
            self.same_cnt,
            self.repo_dist,
            win_ids_u16,
            tgt_cats_u8,
            elig_u8,
            T_pred,
            seg_starts_i32,
            seg_ends_i32,
            seg_rids_i32,
            lut_same=self.lut_same,
            lut_cross=self.lut_cross,
            lut_floor=self.lut_floor,
            do_update=do_update,
            out=out_mult_f32,
        )

    def close(self, unlink: bool = False):
        self.same_cnt = None
        self.repo_dist = None
        self._raw = None
        if unlink and self.shm_path and os.path.exists(self.shm_path):
            try:
                os.unlink(self.shm_path)
            except OSError:
                pass


class SharedTokenSelfRHO:
    """Shared `/dev/shm` `uint8[total_toks]` Pass-1 NLL reference table (`255 = unseen`, `0.05`-nat steps)."""

    def __init__(self, shm_path: str, total_toks: int, create_init: bool, barrier_fn=None):
        self.shm_path = shm_path
        self.total_toks = max(1, int(total_toks))
        self.enabled = True
        if create_init:
            parent = os.path.dirname(shm_path) or "/tmp"
            os.makedirs(parent, exist_ok=True)
            with open(shm_path, "wb") as f:
                f.truncate(self.total_toks)
            mm_init = np.memmap(shm_path, dtype=np.uint8, mode="r+", shape=(self.total_toks,))
            chunk = 64 * 1024 * 1024
            for off in range(0, self.total_toks, chunk):
                mm_init[off:min(self.total_toks, off + chunk)] = 255
            del mm_init
        if barrier_fn is not None:
            barrier_fn()
        self.q8 = np.memmap(shm_path, dtype=np.uint8, mode="r+", shape=(self.total_toks,))

    def gather_prev_q8(self, corp_idx: np.ndarray, out_u8: np.ndarray) -> np.ndarray:
        """Vectorized CPU gather of Pass-1 quantized NLLs (`255` where `corp_idx < 0`)."""
        n = len(corp_idx)
        out_u8[:n] = 255
        valid = (corp_idx >= 0) & (corp_idx < self.total_toks)
        if valid.any():
            out_u8[:n][valid] = self.q8[corp_idx[valid]]
        return out_u8

    def scatter_pass1_q8(self, corp_idx: np.ndarray, new_q8: np.ndarray):
        """Async host writeback of newly observed Pass-1 NLLs (`new_q8 < 255`)."""
        if self.q8 is None:
            return
        n = min(len(corp_idx), len(new_q8))
        if n <= 0:
            return
        ci = corp_idx[:n]
        nq = new_q8[:n]
        valid = (nq < 255) & (ci >= 0) & (ci < self.total_toks)
        if valid.any():
            self.q8[ci[valid]] = nq[valid]

    def coverage_fraction(self, sample_stride: int = 4096) -> float:
        if self.q8 is None or self.total_toks <= 0:
            return 0.0
        sl = self.q8[::max(1, int(sample_stride))]
        return float(np.mean(sl < 255)) if len(sl) > 0 else 0.0

    def close(self, unlink: bool = False):
        self.q8 = None
        if unlink and self.shm_path and os.path.exists(self.shm_path):
            try:
                os.unlink(self.shm_path)
            except OSError:
                pass


def pick_shm_dir(required_bytes: int, fallback_dir: str) -> str:
    """Uses `/dev/shm` when sufficient space exists, falling back cleanly to `fallback_dir`."""
    try:
        if os.path.isdir("/dev/shm"):
            free_b = shutil.disk_usage("/dev/shm").free
            if free_b > required_bytes + (512 << 20):
                return "/dev/shm"
    except Exception:
        pass
    os.makedirs(fallback_dir, exist_ok=True)
    return fallback_dir
