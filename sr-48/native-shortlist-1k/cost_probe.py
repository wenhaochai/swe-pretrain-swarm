"""Offline target-routed output rows per token, not a timing benchmark. Run with python -I."""
import hashlib
import json
from pathlib import Path

import numpy as np

SOURCE = Path('/data/train/tokens.bin')
VOCAB, BLOCK, WIDTH, N = 128256, 4096, 4096, 2048
SEEDS = {'split': 4800, 'fit': 4801, 'eval': 4802}


def main():
    src = np.memmap(SOURCE, mode='r', dtype='<u4')
    pairs = len(src) // (2 * WIDTH)
    # Split each adjacent pair of full windows across pools to cover the same corpus span.
    rng = lambda key: np.random.Generator(np.random.PCG64(SEEDS[key]))
    side = rng('split').integers(2, size=pairs)
    def starts(key):
        p = rng(key).choice(pairs, N, replace=False)
        return WIDTH * (2 * p + (side[p] if key == 'fit' else 1 - side[p]))
    fit, held = starts('fit'), starts('eval')
    assert np.min(np.diff(np.sort(np.r_[fit, held]))) >= WIDTH

    def window(i):
        x = src[i:i + WIDTH]
        if len(x) != WIDTH or x.max() >= VOCAB:
            raise ValueError('Unexpected token data')
        return x

    counts = np.zeros(VOCAB, dtype=np.int64)
    for i in fit:
        counts += np.bincount(window(i), minlength=VOCAB)
    ordinal = np.empty_like(counts)
    ordinal[np.argsort(-counts, kind='stable')] = np.arange(VOCAB)

    result = dict(source=str(SOURCE), dtype='<u4', source_tokens=len(src), vocab=VOCAB,
                  block=BLOCK, tokens_per_slice=WIDTH, slices_per_split=N, tokens_per_split=N*WIDTH,
                  sampling='Randomly split adjacent pairs of aligned slices, then independently sample each pool without replacement; incomplete pair excluded.',
                  seeds=SEEDS, generator='numpy PCG64', numpy_version=np.__version__,
                  starts_sha256_le_i8={k: hashlib.sha256(v.astype('<i8').tobytes()).hexdigest()
                                       for k, v in [('fit', fit), ('eval', held)]},
                  ranking='Shared fit counts descending, ties by ascending native token ID, including unseen IDs.',
                  metric='Per evaluation token: shortlist plus one gate per tail group; add only the true width of the target group for a tail token.',
                  layouts=[])
    for short in (1024, 4096):
        widths = np.minimum(BLOCK, VOCAB - np.arange(short, VOCAB, BLOCK))
        tail_counts = np.zeros(len(widths), dtype=np.int64)
        occupied = 0
        for i in held:
            ranks = ordinal[window(i)]
            hist = np.bincount((ranks[ranks >= short] - short) // BLOCK, minlength=len(widths))
            occupied += np.count_nonzero(hist)
            tail_counts += hist
        total = N * WIDTH
        head = total - int(tail_counts.sum())
        root = short + len(widths)
        conditional = int(tail_counts @ widths) / total
        result['layouts'].append(dict(short=short, groups=len(widths), root_rows=root,
            shortlist_tokens=head, shortlist_coverage=head/total, eval_tokens_by_tail_group=tail_counts.tolist(),
            final_group_width=int(widths[-1]), mean_conditional_rows=conditional,
            mean_root_plus_conditional_rows=root + conditional, mean_occupied_tail_groups_per_slice=occupied/N))
    Path(__file__).with_name('cost_results.json').write_text(json.dumps(result, indent=2) + '\n')


if __name__ == '__main__':
    main()
