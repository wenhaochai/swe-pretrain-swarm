"""Drop-in wrapper for rotating, one-window-per-session train packer with Golden-Ratio QMC `<tool_args>`-proportional window sampling."""
import heapq
import numpy as np

_PHI_INV = 0.6180339887498949
_PHI2_INV = 0.3819660112501051


def build_arg_block_prefix(cats_mmap: np.ndarray, block: int = 256) -> np.ndarray:
    """Builds O(N/block)-memory int32 prefix sum of `<tool_args>` tokens (`cats in {6, 7, 9}`) at `block`-token resolution."""
    n = int(len(cats_mmap))
    blk = max(1, int(block))
    n_blk = (n + blk - 1) // blk
    out = np.zeros(n_blk + 1, dtype=np.int32)
    if n == 0:
        return out
    chunk_blks = 16384  # 4M tokens per vectorized chunk (`4 MB` L2-friendly slice)
    acc = 0
    for b0 in range(0, n_blk, chunk_blks):
        b1 = min(n_blk, b0 + chunk_blks)
        t0 = b0 * blk
        t1 = min(n, b1 * blk)
        seg = np.asarray(cats_mmap[t0:t1], dtype=np.uint8)
        is_arg = ((seg == 6) | (seg == 7) | (seg == 9)).astype(np.uint8)
        rem = (b1 - b0) * blk - len(is_arg)
        if rem > 0:
            is_arg = np.pad(is_arg, (0, rem), mode="constant")
        blk_cnts = is_arg.reshape(b1 - b0, blk).sum(axis=1, dtype=np.int32)
        cs = np.cumsum(blk_cnts, dtype=np.int32) + acc
        out[b0 + 1 : b1 + 1] = cs
        acc = int(cs[-1])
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
        arg_cs=None,
        arg_cs_block=256,
        win_sample_mode="prop_exact",
        win_prop_alpha=0.15,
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
        lo_full = lo[full]
        warm = min(max(0, int(ctx_warmup)), T // 4)
        key = ids if sess_hashes is None else (sess_hashes[ids].astype(np.int64) & 0x7FFFFFFF)

        use_prop = (
            arg_cs is not None
            and len(arg_cs) > 1
            and str(win_sample_mode) == "prop_exact"
            and len(ids) > 0
        )
        if use_prop:
            blk = max(1, int(arg_cs_block))
            max_cs = len(arg_cs) - 1
            alpha = max(0.0, float(win_prop_alpha))
            ep_i = int(epoch)
            starts_out = np.empty(len(ids), dtype=np.int64)
            warms_out = np.empty(len(ids), dtype=np.int64)
            for k_i in range(len(ids)):
                L_i = int(lens[k_i])
                slo_i = int(lo_full[k_i])
                max_off = L_i - T
                if max_off <= 0:
                    starts_out[k_i] = slo_i
                    warms_out[k_i] = 0
                    continue
                K = min(max_off + 1, 64)
                cands = np.linspace(0, max_off, K, dtype=np.int64)
                b0 = np.minimum(max_cs, (slo_i + cands) // blk)
                b1 = np.minimum(max_cs, (slo_i + cands + T + blk - 1) // blk)
                n_a = np.maximum(0, arg_cs[b1] - arg_cs[b0]).astype(np.float64)
                mean_a = max(1.0, float(n_a.mean()))
                w = n_a + alpha * mean_a
                cdf = np.cumsum(w)
                hv = int(key[k_i])
                u0 = ((hv * 2654435761) & 0xFFFFFFFF) / 4294967296.0
                u = (u0 + ep_i * _PHI_INV) % 1.0
                ci = min(K - 1, int(np.searchsorted(cdf, u * float(cdf[-1]), side="right")))
                off_sel = int(cands[ci])
                if 0 < ci < K - 1:
                    gap = int(cands[ci + 1] - cands[ci])
                    if gap > 1:
                        u_jit = ((u0 * 97.0) + ep_i * _PHI2_INV) % 1.0
                        off_sel = min(max_off, off_sel + int(u_jit * gap))
                starts_out[k_i] = slo_i + off_sel
                warms_out[k_i] = warm if off_sel > 0 else 0
            bins = [
                [seg]
                for seg in zip(
                    ids.tolist(),
                    starts_out.tolist(),
                    (starts_out + T).tolist(),
                    warms_out.tolist(),
                )
            ]
        else:
            stride = max(1, T // 2)
            count = (lens - T + stride - 1) // stride + 1
            win = (int(epoch) + key) % count
            offset = np.minimum(win * stride, lens - T)
            start = lo_full + offset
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
