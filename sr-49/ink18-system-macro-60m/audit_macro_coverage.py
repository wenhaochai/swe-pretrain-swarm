"""Train-only coverage of the frozen tiny-fixture tokenizer. Does not fit anything.

Pass the smoke checkpoint tokenizer and the number of leading native rows reserved
for the fixture. Results are aggregate source-token counts, not model BPB or speed.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('checkpoint_tokenizer', type=Path)
    ap.add_argument('--exclude-first', type=int, required=True)
    ap.add_argument('--sample', type=int, default=2048)
    args = ap.parse_args()
    macros = set(json.loads(args.checkpoint_tokenizer.read_text())['system_bodies'])
    codec = Tokenizer.from_file('/data/tokenizer/tokenizer.json')
    offsets = np.load('/data/train/offsets.npy', mmap_mode='r', allow_pickle=False)
    tokens = np.memmap('/data/train/tokens.bin', mode='r', dtype=np.uint32)
    header = codec.encode('<|start_header_id|>system<|end_header_id|>', add_special_tokens=False).ids
    bos = codec.token_to_id('<|begin_of_text|>')
    eot = codec.token_to_id('<|eot_id|>')
    indices = np.random.default_rng(4905).choice(len(offsets) - args.exclude_first, args.sample, replace=False) + args.exclude_first
    hits = closed = total = removed = 0
    for row in sorted(indices):
        lo, hi = map(int, offsets[row])
        total += hi - lo
        prefix = tokens[lo:min(hi, lo + 16384)]
        start = int(bool(len(prefix)) and prefix[0] == bos)
        end_header = start + len(header)
        if prefix[start:end_header].tolist() != header:
            continue
        ends = np.flatnonzero(prefix[end_header:] == eot)
        if not len(ends):
            continue
        closed += 1
        length = int(ends[0])
        body = codec.decode(prefix[end_header:end_header + length].tolist(), skip_special_tokens=False)
        if body in macros:
            hits += 1
            removed += length - 1
    print(json.dumps(dict(seed=4905, excluded=args.exclude_first, sampled=args.sample,
                         frozen_bodies=len(macros), closed_system=closed, exact_matches=hits,
                         native_tokens=total, native_tokens_saved_if_replaced=removed,
                         native_fraction_saved=removed / total), indent=2))


if __name__ == '__main__':
    main()
