"""Separate macro length effects from session-hash and prompt-shard changes."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from exposure import paired_inputs, measure


def main(seed):
    for name, ids, cats, bounds, hashes, shards, k, tok in paired_inputs(seed):
        if name == 'plain':
            base_hashes, base_shards, base_k = hashes, shards, k
            cases = [('plain', hashes, shards, k)]
        else:
            cases = [('macro_fixed_both', base_hashes, base_shards, base_k),
                     ('macro_own_hash', hashes, base_shards, base_k),
                     ('macro_own_both', hashes, shards, k)]
        for arm, h, s, n in cases:
            for size in (16384, 32768):
                counts = sum(measure(ids, cats, bounds, h, s, n, tok, size, e) for e in range(8))
                slots, _, nbytes = counts
                print(seed, arm, size, slots, nbytes, f'{nbytes/slots:.8f}', flush=True)


if __name__ == '__main__':
    main(int(sys.argv[1]))
