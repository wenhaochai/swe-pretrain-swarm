"""Data-free static sizes, not peak GPU memory. Run with python -IB shard_sizes.py."""
from pathlib import Path
import json
import math
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent / 'recipe'))
import train


def main():
    sys.argv = [sys.argv[0], '--data', 'unused', '--out', 'unused']
    a = train.parse()
    with train.torch.device('meta'):
        m = train.M.Inkling2Mini(train._build_inkling_cfg(a, a.target_vocab, 0, 1, a.seq_len))
    # Same canonical matrix order, balanced contiguous ranges and padding as ShardedInklingMuonH.
    groups = {}
    for blk in m.layers:
        for p in blk.parameters():
            if p.ndim == 2:
                groups.setdefault(tuple(sorted(p.shape)), []).append(blk.layer_idx)
    world = 8
    parked = [0] * world
    gather = 0
    for shape, owners in groups.items():
        per = math.ceil(len(owners) / world)
        row = 4 * math.prod(shape)
        gather = max(gather, per * world * row)
        for pos, idx in enumerate(owners):
            if 6 <= idx < 12:
                parked[pos // per] += row
    assert sum(parked) == 4 * sum(p.numel() for b in m.layers[6:12] for p in b.parameters() if p.ndim == 2)
    print(json.dumps(dict(parked_fp32_clone_bytes_by_rank=parked,
                          largest_single_fp32_trunk_gather_bytes=gather), indent=2))


if __name__ == '__main__':
    main()
