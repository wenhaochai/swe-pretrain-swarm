"""Drop-in wrapper for rotating, one-window-per-session train packer (credit: sr-56/bulk-rotate-pack@5e7d2901)
with optional Weyl QMC `<tool_args>`-weighted window selection (`#4f1a7f2` / `#5eb41b1`).
"""
import heapq
import numpy as np

_PHI = 0.6180339887498949
_ARG_CDF_CACHE = {}


def _get_arg_win_cdfs(offs: np.ndarray, cats_mmap: np.ndarray, T: int, warm: int, gamma: float, alpha: float):
    key = (id(offs), int(offs.shape[0]), int(T), int(warm), round(float(gamma), 6), round(float(alpha), 6))
    cached = _ARG_CDF_CACHE.get(key)
    if cached is not None:
        return cached
    S = max(1, T // 2)
    n_docs = len(offs)
    cdf_starts = np.full(n_docs, -1, dtype=np.int64)
    cdf_counts = np.zeros(n_docs, dtype=np.int32)
    cdf_chunks = []
    cur = 0
    for s_idx in range(n_docs):
        slo = int(offs[s_idx, 0])
        shi = int(offs[s_idx, 1])
        n = shi - slo
        if n <= T:
            continue
        n_win = (n - T + S - 1) // S + 1
        cdf_starts[s_idx] = cur
        cdf_counts[s_idx] = n_win
        cur += n_win
        c_doc = cats_mmap[slo:shi]
        is_arg = (c_doc == 6) | (c_doc == 7)
        ps = np.empty(n + 1, dtype=np.int32)
        ps[0] = 0
        np.cumsum(is_arg, dtype=np.int32, out=ps[1:])
        cnts = np.empty(n_win, dtype=np.float64)
        cnts[0] = float(ps[T] - ps[0])
        for j in range(1, n_win):
            off_j = min(j * S, n - T)
            cnts[j] = float(ps[off_j + T] - ps[off_j + warm])
        w = np.power(cnts, float(gamma))
        w_max = float(w.max())
        if w_max <= 0.0:
            cdf = np.arange(1, n_win + 1, dtype=np.float64) / float(n_win)
        else:
            w = w + float(alpha) * float(w.mean())
            cdf = np.cumsum(w)
            cdf /= float(cdf[-1])
        cdf[-1] = 1.0
        cdf_chunks.append(cdf)
    cdf_flat = np.concatenate(cdf_chunks) if cdf_chunks else np.empty(0, dtype=np.float64)
    if len(_ARG_CDF_CACHE) >= 8:
        _ARG_CDF_CACHE.clear()
    _ARG_CDF_CACHE[key] = (cdf_flat, cdf_starts, cdf_counts)
    return _ARG_CDF_CACHE[key]


def bulk_rotating(original):
    def pack(
        offs,
        T,
        sess_indices=None,
        one_win_per_sess=True,
        sess_hashes=None,
        ctx_warmup=8192,
        epoch=0,
        cats_mmap=None,
        arg_win_gamma=0.0,
        arg_win_alpha=0.02,
    ):
        if not one_win_per_sess or T <= 0 or not -(1 << 62) <= epoch < (1 << 62):
            return original(
                offs, T, sess_indices, one_win_per_sess, sess_hashes, ctx_warmup, epoch,
                cats_mmap=cats_mmap, arg_win_gamma=arg_win_gamma, arg_win_alpha=arg_win_alpha,
            )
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
        warm = min(max(0, int(ctx_warmup)), T // 4)
        if cats_mmap is not None and float(arg_win_gamma) > 0.0 and len(ids) > 0:
            cdf_flat, cdf_starts, cdf_counts = _get_arg_win_cdfs(
                offs, cats_mmap, int(T), int(warm), float(arg_win_gamma), float(arg_win_alpha)
            )
            win = np.zeros(len(ids), dtype=np.int64)
            gt_mask = lens > T
            if np.any(gt_mask):
                gt_pos = np.flatnonzero(gt_mask)
                u_all = (((key[gt_pos].astype(np.float64) + 0.5) / 2147483648.0) + float(epoch) * _PHI) % 1.0
                for k_i, pos_i in enumerate(gt_pos):
                    sid = int(ids[pos_i])
                    c_st = int(cdf_starts[sid])
                    c_n = int(cdf_counts[sid])
                    if c_st >= 0 and c_n > 1:
                        w_sel = int(np.searchsorted(cdf_flat[c_st:c_st + c_n], float(u_all[k_i]), side="right"))
                        win[pos_i] = min(w_sel, c_n - 1)
                    else:
                        win[pos_i] = int((int(epoch) + int(key[pos_i])) % max(1, int(count[pos_i])))
        else:
            win = (int(epoch) + key) % count
        offset = np.minimum(win * stride, lens - T)
        start = lo[full] + offset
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
