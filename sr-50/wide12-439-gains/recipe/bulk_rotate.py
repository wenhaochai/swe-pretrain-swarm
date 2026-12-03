"""Drop-in wrapper for rotating, one-window-per-session train packer (credit: sr-56/bulk-rotate-pack@5e7d2901)."""
import heapq
import numpy as np


def bulk_rotating(original):
    def pack(offs, T, sess_indices=None, one_win_per_sess=True, sess_hashes=None, ctx_warmup=8192, epoch=0):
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
