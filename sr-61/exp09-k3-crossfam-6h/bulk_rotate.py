"""Drop-in wrapper for rotating, one-window-per-session train packer (credit: sr-56/bulk-rotate-pack@5e7d2901)."""
import heapq
import numpy as np


def _sample_prop_wins(
    lo_full: np.ndarray,
    lens: np.ndarray,
    count: np.ndarray,
    key: np.ndarray,
    T: int,
    stride: int,
    epoch: int,
    arg_blk_cs: np.ndarray,
    arg_blk: int,
    prop_alpha: float,
) -> np.ndarray:
    """Proportional arg-dense window selection (`p(w) ∝ n_args(w) + prop_alpha * mean(n_args)`) with
    low-discrepancy golden-ratio quasirandom epoch phasing so high-arg windows are visited proportionally
    without consecutive-epoch clumping."""
    n = len(lens)
    win = np.zeros(n, dtype=np.int64)
    n_cs = len(arg_blk_cs) - 1
    inv_blk = 1.0 / float(arg_blk)
    phi = 0.6180339887498949
    ep_phase = (int(epoch) * phi) % 1.0
    for i in range(n):
        c = int(count[i])
        if c <= 1:
            continue
        ln = int(lens[i])
        lo_i = int(lo_full[i])
        offs_w = np.minimum(np.arange(c, dtype=np.int64) * stride, ln - T)
        b0 = np.clip((lo_i + offs_w) // arg_blk, 0, n_cs)
        b1 = np.clip((lo_i + offs_w + T) // arg_blk, 0, n_cs)
        cnt = np.maximum(0, arg_blk_cs[b1] - arg_blk_cs[b0]).astype(np.float64)
        s_cnt = float(cnt.sum())
        if s_cnt > 0.0:
            wt = cnt + float(prop_alpha) * (s_cnt / float(c))
            cdf = np.cumsum(wt)
            cdf /= cdf[-1]
            # Low-discrepancy per-session golden-ratio phase
            h = (int(key[i]) * 2654435761) & 0xFFFFFFFF
            u = (h / 4294967296.0 + ep_phase) % 1.0
            w = int(np.searchsorted(cdf, u, side="right"))
            if w >= c:
                w = c - 1
            win[i] = w
        else:
            win[i] = (int(epoch) + int(key[i])) % c
    return win


def bulk_rotating(original):
    def pack(
        offs,
        T,
        sess_indices=None,
        one_win_per_sess=True,
        sess_hashes=None,
        ctx_warmup=8192,
        epoch=0,
        arg_blk_cs=None,
        arg_blk: int = 256,
        prop_alpha: float = -1.0,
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
        lo_full = lo[full]
        lens = length[full]
        stride = max(1, T // 2)
        count = (lens - T + stride - 1) // stride + 1
        key = ids if sess_hashes is None else (sess_hashes[ids].astype(np.int64) & 0x7FFFFFFF)
        if arg_blk_cs is not None and float(prop_alpha) >= 0.0 and len(ids) > 0:
            win = _sample_prop_wins(
                lo_full, lens, count, key, int(T), int(stride), int(epoch),
                arg_blk_cs, int(arg_blk), float(prop_alpha),
            )
        else:
            win = (int(epoch) + key) % count
        offset = np.minimum(win * stride, lens - T)
        start = lo_full + offset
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
