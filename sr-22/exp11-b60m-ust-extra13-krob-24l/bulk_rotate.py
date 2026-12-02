"""Drop-in wrapper for rotating 1-window-per-session & Golden-Phase Partition Tiling (#30a4279) train packers."""
import heapq
import numpy as np


def _golden_partition_segs(L: int, T: int, warm: int, epoch: int, hv: int):
    """Exact Golden-Phase Partition Tiling (#30a4279): every target in [1, L) is supervised ONCE per epoch.
    Only the final segment (ending at `shi`, where `toks[shi-1] == eos_id`) can have length `< T` and enter FFD packing;
    all interior segments have exact length `T` (`full_bins`).
    """
    if L <= T:
        return [(0, L, 0)]
    warm = min(max(16, int(warm)), max(16, T // 4))
    S = max(1, T - warm)
    segs = [(0, T, 0)]
    sup_cursor = T
    if int(epoch) > 0 and sup_cursor < L:
        max_shift = min(S // 2, T - warm)
        u = ((int(epoch) * 0.6180339887498949) + ((int(hv) & 0xFFFFFFFF) / 4294967296.0)) % 1.0
        shift = int(round(u * max_shift))
        lo1 = max(0, T - warm - shift)
        hi1 = min(L, lo1 + T)
        if hi1 > T:
            segs.append((lo1, hi1, T - lo1))
            sup_cursor = hi1
    while sup_cursor < L:
        lo = max(0, sup_cursor - warm)
        hi = min(L, lo + T)
        segs.append((lo, hi, sup_cursor - lo))
        sup_cursor = hi
    return segs


def bulk_rotating(original):
    def pack(
        offs,
        T,
        sess_indices=None,
        one_win_per_sess=True,
        sess_hashes=None,
        ctx_warmup=8192,
        epoch=0,
        golden_tile=False,
    ):
        if golden_tile and -(1 << 62) <= epoch < (1 << 62):
            if sess_indices is None:
                idx = np.arange(len(offs), dtype=np.int64)
            elif isinstance(sess_indices, np.ndarray):
                idx = sess_indices.astype(np.int64, copy=False)
            else:
                idx = np.fromiter(sess_indices, dtype=np.int64)
            lo_arr = offs[idx, 0].astype(np.int64, copy=False)
            hi_arr = offs[idx, 1].astype(np.int64, copy=False)
            warm = min(max(0, int(ctx_warmup)), max(1, T // 4))
            full_bins = []
            short_items = []
            for k in range(len(idx)):
                sid = int(idx[k])
                slo = int(lo_arr[k])
                shi = int(hi_arr[k])
                L = shi - slo
                if L <= 0:
                    continue
                if L <= T:
                    if L == T:
                        full_bins.append([(sid, slo, shi, 0)])
                    else:
                        short_items.append((-L, sid, slo, shi, 0))
                else:
                    hv = int(sess_hashes[sid]) & 0x7FFFFFFF if sess_hashes is not None else sid
                    for r_lo, r_hi, sf in _golden_partition_segs(L, T, warm, epoch, hv):
                        seg_l = r_hi - r_lo
                        if seg_l == T:
                            full_bins.append([(sid, slo + r_lo, slo + r_hi, sf)])
                        else:
                            short_items.append((-seg_l, sid, slo + r_lo, slo + r_hi, sf))
            short_items.sort()
            packed, heap = [], []
            for neg_len, sid, a, b, sf in short_items:
                if heap and heap[0][0] - neg_len <= T:
                    used, i = heapq.heappop(heap)
                    packed[i].append((sid, a, b, sf))
                    if used - neg_len < T:
                        heapq.heappush(heap, (used - neg_len, i))
                else:
                    i = len(packed)
                    packed.append([(sid, a, b, sf)])
                    if -neg_len < T:
                        heapq.heappush(heap, (-neg_len, i))
            return full_bins + packed

        if not one_win_per_sess or not -(1<<62) <= epoch < (1<<62):
            return original(offs, T, sess_indices, one_win_per_sess, sess_hashes, ctx_warmup, epoch)
        if sess_indices is None:
            idx = np.arange(len(offs), dtype=np.int64)
        elif isinstance(sess_indices, np.ndarray):
            idx = sess_indices.astype(np.int64, copy=False)
        else:
            idx = np.fromiter(sess_indices, dtype=np.int64)
        lo = offs[idx,0].astype(np.int64, copy=False)
        hi = offs[idx,1].astype(np.int64, copy=False)
        length = hi - lo
        full = length >= T
        ids = idx[full]; lens = length[full]; stride = max(1, T//2)
        count = (lens - T + stride - 1)//stride + 1
        key = ids if sess_hashes is None else (sess_hashes[ids].astype(np.int64) & 0x7fffffff)
        win = (epoch + key) % count
        offset = np.minimum(win * stride, lens - T)
        start = lo[full] + offset
        warm = min(max(0, int(ctx_warmup)), T//4)
        bins = [[seg] for seg in zip(ids.tolist(), start.tolist(), (start+T).tolist(),
                                      ((win!=0)*warm).tolist())]
        small = (length > 0) & ~full
        items = sorted(zip((-length[small]).tolist(), idx[small].tolist(), lo[small].tolist(), hi[small].tolist()))
        packed, heap = [], []
        for neg_len, sid, a, b in items:
            seg = (sid,a,b,0)
            if heap and heap[0][0] - neg_len <= T:
                used, i = heapq.heappop(heap); packed[i].append(seg)
                if used - neg_len < T: heapq.heappush(heap,(used-neg_len,i))
            else:
                i = len(packed); packed.append([seg]); heapq.heappush(heap,(-neg_len,i))
        return bins + packed
    return pack
