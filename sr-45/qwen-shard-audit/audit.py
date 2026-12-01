"""Replay selection only. Neither the source corpus nor a fitted tokenizer is decoded."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np


def audit(offsets, shard):
    starts = offsets[:, 0]
    assert np.all(offsets[1:, 0] >= offsets[:-1, 1])
    selected = set()
    ranks = []
    for rank in range(8):
        lengths = []

        class Decoder:
            def decode_body(self, src, lo, hi):
                i = int(np.searchsorted(starts, lo, side='right') - 1)
                assert starts[i] <= lo < hi <= offsets[i, 1] and i not in selected
                selected.add(i)
                lengths.append(hi-lo)
                return str(hi-lo), False, False

        class ProxyTokenizer:
            def encode_batch(self, texts, workers):
                return [np.broadcast_to(np.uint16(0), (int(t),)) for t in texts]

        docs = shard(None, offsets, Decoder(), ProxyTokenizer(), 0, rank, 8, 4096, 8_388_608)
        assert [len(d) for d in docs] == lengths
        ranks.append(dict(sessions=len(lengths), source_positions=sum(lengths)))
    return dict(ranks=ranks, selected_sessions=len(selected), total_sessions=len(offsets),
                selected_source_positions=sum(r['source_positions'] for r in ranks),
                total_source_positions=int((offsets[:, 1]-starts).sum()))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('recipe', type=Path)
    p.add_argument('train_offsets', type=Path)
    a = p.parse_args()
    assert hashlib.sha256((a.recipe/'data.py').read_bytes()).hexdigest() == '45012471e01c7e565c4bc67d55089a41fef53e53538186af64d6a91f4321aee6'
    sys.path.insert(0, str(a.recipe.resolve()))
    from data import shard
    print(json.dumps(audit(np.load(a.train_offsets, allow_pickle=False), shard), indent=2))
