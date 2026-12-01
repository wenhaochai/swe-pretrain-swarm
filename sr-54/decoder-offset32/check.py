"""Warm source-decoder comparison. Run python3 -IB check.py."""
import json
from pathlib import Path
import sys
import time

import numpy as np
import pyarrow as pa

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent/'full-role-setup/recipe'), '/task']
import train as T
from packed32 import PackedBytes
from source_bytes import PackedBytes as Wide


def edges():
    parts = [b'', b'\xf0\x9f', b'\x8d\x93', b'\0', b'\xff']
    for limit in (2, 6, 99):
        table = PackedBytes(parts, small_limit=limit)
        assert (table.small is not None) == (limit>=6)
        for ids in ([], [0], [1,2], [1,2,4,3,1,2], [2,0,1], [0]*8):
            assert table.text(ids) == b''.join(parts[i] for i in ids).decode('utf-8','replace')
        try: table.text([len(parts)] * 5)
        except pa.ArrowIndexError: pass
        else: raise AssertionError('bounds check missing')


def bench():
    toks, offs = T.load_source_tokens('/data/train')
    dec = [T.SourceDecoder('/data/tokenizer/tokenizer.json') for _ in range(2)]
    tables = [fn(d.pb) for fn,d in zip((Wide,PackedBytes),dec)]
    for d,t in zip(dec,tables): d.decode_pieces = t.text
    rng = np.random.default_rng(5454)
    full = [tuple(map(int,offs[i])) for i in rng.choice(len(offs),384,replace=False)]
    slices = []
    for lo,hi in full:
        a = lo + int(rng.integers(max(1,hi-lo-4096+1)))
        slices.append((a,min(hi,a+4096)))
    for name,bounds in [('full',full),('slices',slices)]:
        for lo,hi in bounds: assert dec[0].decode_body(toks,lo,hi) == dec[1].decode_body(toks,lo,hi)
        rows = []
        for k in range(6):
            row = [None,None]
            for j in (k%2,1-k%2):
                w,c = time.perf_counter(),time.process_time()
                for lo,hi in bounds: dec[j].decode_body(toks,lo,hi)
                row[j] = [time.perf_counter()-w,time.process_time()-c]
            rows.append(row)
        print(json.dumps(dict(workload=name,ranges=len(bounds),tokens=sum(hi-lo for lo,hi in bounds),
                              conservative_narrow=sum(tables[1].small is not None and (hi-lo)*tables[1].max_piece<=tables[1].small_limit for lo,hi in bounds),rows=rows)),flush=True)


if __name__=='__main__': edges(); bench()
