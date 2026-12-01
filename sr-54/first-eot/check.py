"""Check fit selectors across the train set; time warm scans on a fixed sample."""
import json
from pathlib import Path
import statistics
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from first_eot import first_end


def parent(head, token):
    hits = np.flatnonzero(head == token)
    return int(hits[0]) + 1 if len(hits) else 0


def main():
    for n in (0, 1, 2, 4095, 4096, 4097, 8192, 9001):
        for pos in (-1, 0, 1, 4095, 4096, 4097, n-1):
            head = np.zeros(n, dtype=np.uint32)
            if 0 <= pos < n:
                head[pos::29] = 42
            assert first_end(head, 42) == parent(head, 42)
    with open('/data/tokenizer/tokenizer.json') as f:
        token = next(t['id'] for t in json.load(f)['added_tokens'] if t['content'] == '<|eot_id|>')
    toks = np.memmap('/data/train/tokens.bin', mode='r', dtype=np.uint32)
    ranges = []
    early = late = absent = 0
    for lo, hi in np.load('/data/train/offsets.npy'):
        lo, hi = int(lo), int(hi)
        if hi-lo <= 4096:
            continue
        end = min(hi, lo + max(4096, (hi-lo)//4))
        head = toks[lo:end]
        a, b = parent(head, token), first_end(head, token)
        assert a == b, (lo, hi)
        early += 0 < a <= 4096
        late += a > 4096
        absent += a == 0
        ranges.append((lo, end))
    print('exact headers',len(ranges),'early/late/absent',early,late,absent,flush=True)
    ids = np.random.default_rng(1337).choice(len(ranges), min(5600,len(ranges)), replace=False)
    spans = [ranges[i] for i in ids]
    rows = []
    for pair in range(6):
        row = [None,None]; sums = [0,0]
        for arm in (pair%2,1-pair%2):
            fn = (parent,first_end)[arm]
            w, c = time.perf_counter(), time.process_time()
            sums[arm] = sum(fn(toks[lo:end],token) for lo,end in spans)
            row[arm] = (time.perf_counter()-w,time.process_time()-c)
        assert sums[0] == sums[1]
        rows.append(row)
        print('pair',pair,row,flush=True)
    print('median paired wall and cpu ratios',[statistics.median(r[0][j]/r[1][j] for r in rows) for j in range(2)])


if __name__ == '__main__':
    main()
