"""Drop-in wrapper for rotating, one-window-per-session train packer (credit: sr-56/bulk-rotate-pack@5e7d2901),
upgraded with Group [B] Golden-Ratio Stratified `<tool_args>`-proportional (`prop20`) CDF window sampling.
"""
import heapq
import time
import numpy as np


class PropWindowTable:
    """Precomputed per-session `<tool_args>`-weighted CDF over stride-`T//2` windows.

    Memory: ~4 bytes per multi-window (`< 1 MB` for 48K sessions at `T=32768`).
    Dataset-agnostic (§1.2 compliant): uses only runtime per-window `<tool_args>` (`cat in {6,7}`)
    counts and per-session mean; smoothly falls back to uniform whenever `gamma <= 0`, `cats is None`,
    or a session has zero `<tool_args>` tokens.
    """

    def __init__(self, offs: np.ndarray, cats: np.ndarray, T: int, gamma: float = 2.0, alpha: float = 0.02):
        t0 = time.perf_counter()
        self.T = int(T)
        self.gamma = float(gamma)
        self.alpha = float(alpha)
        n_docs = len(offs)
        self.ptr = np.zeros(n_docs + 1, dtype=np.int32)
        self.stats = {
            "T": self.T,
            "gamma": self.gamma,
            "alpha": self.alpha,
            "multi_docs": 0,
            "arg_yield": 1.0,
            "mean_ess": 1.0,
            "build_s": 0.0,
        }
        if cats is None or gamma <= 0.0 or T <= 0 or n_docs == 0:
            self.cdfs = np.zeros(0, dtype=np.float32)
            self.valid = False
            return

        lo_all = offs[:, 0].astype(np.int64, copy=False)
        hi_all = offs[:, 1].astype(np.int64, copy=False)
        lens = hi_all - lo_all
        stride = max(1, T // 2)
        counts = np.where(lens >= T, (lens - T + stride - 1) // stride + 1, 0)
        multi = counts >= 2
        cdf_counts = np.where(multi, counts, 0)
        np.cumsum(cdf_counts, out=self.ptr[1:])
        total_w = int(self.ptr[-1])
        self.cdfs = np.empty(total_w, dtype=np.float32)

        multi_ids = np.flatnonzero(multi)
        sum_unif_args = 0.0
        sum_prop_args = 0.0
        sum_ess = 0.0
        n_arg_docs = 0

        for sid in multi_ids.tolist():
            a = int(lo_all[sid])
            b = int(hi_all[sid])
            L = b - a
            m = int(counts[sid])
            seg = cats[a:b]
            is_arg = (seg == 6) | (seg == 7)
            n_full_blk = L // stride
            w_cnt = np.empty(m, dtype=np.float64)
            if T == 2 * stride and n_full_blk >= m:
                blk_c = is_arg[:n_full_blk * stride].reshape(n_full_blk, stride).sum(axis=1, dtype=np.int32)
                w_cnt[:m - 1] = blk_c[:m - 1] + blk_c[1:m]
            else:
                for w in range(m - 1):
                    ws = w * stride
                    w_cnt[w] = float(is_arg[ws:ws + T].sum())
            w_cnt[m - 1] = float(is_arg[L - T:L].sum())

            tot = float(w_cnt.sum())
            p0 = int(self.ptr[sid])
            p1 = int(self.ptr[sid + 1])
            if tot > 0.0:
                mean_c = tot / float(m)
                wt = np.power(w_cnt + self.alpha * mean_c, self.gamma)
                wt_sum = float(wt.sum())
                probs = wt / max(1e-12, wt_sum)
                csum = np.cumsum(probs)
                csum[-1] = 1.0
                self.cdfs[p0:p1] = csum.astype(np.float32)
                sum_unif_args += mean_c
                sum_prop_args += float(np.dot(probs, w_cnt))
                sum_ess += (1.0 / max(1e-12, float(np.dot(probs, probs)))) / float(m)
                n_arg_docs += 1
            else:
                self.cdfs[p0:p1] = np.linspace(1.0 / m, 1.0, m, dtype=np.float32)

        self.valid = True
        self.stats = {
            "T": self.T,
            "gamma": self.gamma,
            "alpha": self.alpha,
            "multi_docs": int(len(multi_ids)),
            "arg_docs": int(n_arg_docs),
            "arg_yield": round(sum_prop_args / max(1e-9, sum_unif_args), 4) if sum_unif_args > 0.0 else 1.0,
            "mean_ess": round(sum_ess / max(1, n_arg_docs), 4) if n_arg_docs > 0 else 1.0,
            "build_s": round(time.perf_counter() - t0, 3),
        }

    def pick_windows(self, ids: np.ndarray, counts: np.ndarray, keys: np.ndarray, epoch: int) -> np.ndarray:
        """Golden-ratio low-discrepancy stratified draw from per-session `prop20` CDF."""
        win = (int(epoch) + keys) % counts
        if not self.valid or len(ids) == 0:
            return win
        phi = 0.6180339887498949
        h_u = (
            ((keys.astype(np.uint64) * np.uint64(2654435761)) & np.uint64(0x7FFFFFFF)).astype(np.float64)
            * (1.0 / 2147483648.0)
        )
        u = np.mod(h_u + (float(epoch) + 0.5) * phi, 1.0)
        p0 = self.ptr[ids]
        p1 = self.ptr[ids + 1]
        has_cdf = (p1 - p0) >= 2
        if not np.any(has_cdf):
            return win
        cdfs = self.cdfs
        out = win.copy()
        for j in np.flatnonzero(has_cdf).tolist():
            lo_p = int(p0[j])
            hi_p = int(p1[j])
            m = hi_p - lo_p
            k = int(np.searchsorted(cdfs[lo_p:hi_p], float(u[j]), side="right"))
            if k >= m:
                k = m - 1
            out[j] = k
        return out


def bulk_rotating(original):
    def pack(
        offs,
        T,
        sess_indices=None,
        one_win_per_sess=True,
        sess_hashes=None,
        ctx_warmup=8192,
        epoch=0,
        win_table=None,
    ):
        if not one_win_per_sess or T <= 0 or not -(1 << 62) <= epoch < (1 << 62):
            return original(offs, T, sess_indices, one_win_per_sess, sess_hashes, ctx_warmup, epoch)
        if sess_indices is None:
            idx = np.arange(len(offs), dtype=np.int64)
        elif isinstance(sess_indices, np.ndarray):
            idx = sess_indices.astype(np.int64, copy=False)
        else:
            idx = np.fromiter(sess_indices, dtype=np.int64)
        lo = offs[idx, 0].astype(np.int64, copy=False)
        hi = offs[idx, 1].astype(np.int64, copy=False)
        length = hi - lo
        full = length >= T
        ids = idx[full]
        lens = length[full]
        stride = max(1, T // 2)
        count = (lens - T + stride - 1) // stride + 1
        key = ids if sess_hashes is None else (sess_hashes[ids].astype(np.int64) & 0x7FFFFFFF)
        if win_table is not None and getattr(win_table, "valid", False) and win_table.T == int(T):
            win = win_table.pick_windows(ids, count, key, int(epoch))
        else:
            win = (int(epoch) + key) % count
        offset = np.minimum(win * stride, lens - T)
        start = lo[full] + offset
        warm = min(max(0, int(ctx_warmup)), T // 4)
        bins = [
            [seg]
            for seg in zip(
                ids.tolist(),
                start.tolist(),
                (start + T).tolist(),
                ((win != 0) * warm).tolist(),
            )
        ]
        small = (length > 0) & ~full
        items = sorted(
            zip(
                (-length[small]).tolist(),
                idx[small].tolist(),
                lo[small].tolist(),
                hi[small].tolist(),
            )
        )
        packed, heap = [], []
        for neg_len, sid, a, b in items:
            seg = (sid, a, b, 0)
            if heap and heap[0][0] - neg_len <= T:
                used, i = heapq.heappop(heap)
                packed[i].append(seg)
                if used - neg_len < T:
                    heapq.heappush(heap, (used - neg_len, i))
            else:
                i = len(packed)
                packed.append([seg])
                heapq.heappush(heap, (-neg_len, i))
        return bins + packed

    return pack
