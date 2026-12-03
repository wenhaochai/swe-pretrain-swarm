"""32K lookup only. Fixed synthetic inputs; no [T,V] allocation, no corpus."""
import json
from pathlib import Path
import statistics
import sys
from time import perf_counter

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'inkling2-sysmacro-copy46'))
from model import _copy_candidates

n, eos = 32768, 32758
rng = np.random.default_rng(46)
noise = rng.integers(0, eos, n, dtype=np.int64)
# Each synthetic record has a repeated template, a recurring argument, and novel fields.
templates = rng.integers(0, eos, (32,12)); arguments = rng.integers(0, eos, (256,8))
mixed = noise.copy().reshape(-1,32)
mixed[:, :12] = templates[rng.integers(0,len(templates),len(mixed))]
mixed[:,16:24] = arguments[rng.integers(0,len(arguments),len(mixed))]
for label, row in [('uniform',noise.copy()), ('template+argument+noise',mixed.ravel()), ('periodic',np.arange(n,dtype=np.int64)%32)]:
    row[1023::1024] = eos  # 32 separate documents per row
    out = _copy_candidates(row,eos)
    samples = []
    for _ in range(31):
        start = perf_counter(); again = _copy_candidates(row,eos); samples.append((perf_counter()-start)*1000)
        assert np.array_equal(out,again)
    print(json.dumps(dict(input=label, n=n, segments=32, repeats=len(samples), hits=int((out>=0).sum()),
                          median_ms=round(statistics.median(samples),3), p95_ms=round(float(np.percentile(samples,95)),3))))
