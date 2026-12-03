"""Drop-in wrapper for parity-disjoint rotating, dead-window-pruned one-window-per-session train packer
(credit: sr-56/bulk-rotate-pack@5e7d2901 + sr-06 parity-Hamiltonian & O(1) `<tool_args>` block pruning)."""
import heapq
import numpy as np


def bulk_rotating(original):
    def pack(
        offs,
        T,
        sess_indices=None,
        one_win_per_sess=True,
        sess_hashes=None,
        ctx_warmup=8192,
        epoch=0,
        args_blk_ps=None,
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
        lo_f = lo[full]
        lens = length[full]
        stride = max(1, T // 2)
        count = (lens - T + stride - 1) // stride + 1
        key = ids if sess_hashes is None else (sess_hashes[ids].astype(np.int64) & 0x7FFFFFFF)
        warm = min(max(0, int(ctx_warmup)), T // 4)
        ep_i = int(epoch)

        # Parity-interleaved Hamiltonian cycle `[0, 2, 4, ..., 1, 3, 5, ...]`:
        # uniform single-epoch marginal AND 0-token consecutive-epoch overlap (`|w_{t+1} - w_t| >= 2`) for all `count >= 5`.
        n_even = (count + 1) // 2
        u = (ep_i + key) % count
        win = np.where(u < n_even, u * 2, (u - n_even) * 2 + 1)

        if args_blk_ps is not None and len(args_blk_ps) > 1 and len(ids) > 0:
            ps_max = len(args_blk_ps) - 1
            multi_pos = np.flatnonzero(count >= 2)
            for p_i in multi_pos.tolist():
                c_i = int(count[p_i])
                l_i = int(lens[p_i])
                lo_i = int(lo_f[p_i])
                max_off = l_i - T
                w_arr = np.arange(c_i, dtype=np.int64)
                off_arr = np.minimum(w_arr * stride, max_off)
                a_arr = lo_i + off_arr
                w_warm = np.where(w_arr == 0, 0, warm)
                blk_lo = np.minimum(ps_max, (a_arr + w_warm) >> 8)
                blk_hi = np.minimum(ps_max, (a_arr + T + 255) >> 8)
                has_a = args_blk_ps[blk_hi] > args_blk_ps[blk_lo]
                if not np.all(has_a) and np.any(has_a):
                    act_evens = w_arr[0::2][has_a[0::2]]
                    act_odds = w_arr[1::2][has_a[1::2]]
                    order = np.concatenate((act_evens, act_odds))
                    win[p_i] = int(order[(ep_i + int(key[p_i])) % len(order)])

        offset = np.minimum(win * stride, lens - T)
        start = lo_f + offset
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
