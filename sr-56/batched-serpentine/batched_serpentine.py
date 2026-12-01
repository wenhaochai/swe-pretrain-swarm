"""Batch up to 64 complete multi-row work-match blocks; preserve RNG sequence."""
import numpy as np


def batched_serpentine(original):
    def permute(shard_bounds, bin_costs, B, bl, work_match_block, seed, epoch):
        n = int(shard_bounds[-1]) if shard_bounds else 0
        if bl <= 1 or B <= 1 or B % bl or n < B:
            return original(shard_bounds, bin_costs, B, bl, work_match_block, seed, epoch)
        width = max(2*B, int(work_match_block)*bl) // B * B
        rng = np.random.default_rng((seed, 99991, epoch))
        parts = [lo + rng.permutation(hi-lo) for lo,hi in zip(shard_bounds,shard_bounds[1:]) if hi>lo]
        perm = np.concatenate(parts) if parts else rng.permutation(n)
        pad = -len(perm) % B
        if pad:
            perm = np.concatenate([perm, rng.integers(0,n,size=pad,dtype=np.int64)])
        blocks = perm[:len(perm)//width*width].reshape(-1,width)
        row = np.arange(width).reshape(bl,-1).copy()
        row[1::2] = row[1::2,::-1].copy()
        for start in range(0,len(blocks),64):
            chunk = blocks[start:start+64]; count = len(chunk)
            noise = np.empty(chunk.shape); steps = np.empty((count,width//B),np.int64)
            for j in range(count):
                noise[j] = rng.uniform(0.,.008,size=width)
                steps[j] = rng.permutation(width//B)
            indices = np.argsort(bin_costs[chunk] + noise,axis=1,kind='mergesort')
            sorted_bins = np.take_along_axis(chunk,indices,axis=1)
            bundles = sorted_bins[:,row.T]
            # The parent stacks each bundle contiguously before its row reduction.
            work = np.ascontiguousarray(bin_costs[bundles]).sum(axis=2)
            order = np.argsort(work,axis=1,kind='mergesort')
            grouped = np.take_along_axis(bundles,order[:,:,None],axis=1).reshape(count,-1,B)
            chunk[:] = np.take_along_axis(grouped,steps[:,:,None],axis=1).reshape(count,width)
        return perm
    return permute
