"""Measure CPU work of the raw-line part of the v2 extra-stream rank splitter, not GPU throughput."""
import hashlib
import itertools
import json
import sys
import time
from contextlib import closing
from pathlib import Path

ref=Path('/opt/start/data_ref')
assert hashlib.sha256((ref/'extra_stream.py').read_bytes()).hexdigest()=='afb09f76f98c7180cd93f31963a2f42610c2d694675984039b1e492ca67ce6b0'
sys.path.insert(0,str(ref))
import extra_stream as es

W=8; N=64
# Tiny train-only panel selected by filesystem schema, not hard-coded corpus names.
files=sorted(Path('/data/train/extra').glob('*/sessions.jsonl.gz')); assert files
panel=[files[i] for i in sorted({0,len(files)//2,len(files)-1})]

def run(shared):
    scanned=lines=0; counts=[0]*W; bs=[0]*W; hashes=[hashlib.sha256() for _ in range(W)]
    t=time.perf_counter(); c=time.process_time()
    for f in panel:
        for stride,pass_idx in [(1,0),(2,0),(2,1)]:
            for single in ([None] if shared else range(W)):
                n=0
                with closing(es._open_gz_lines(str(f))) as it:
                    for i,line in enumerate(itertools.islice(it,N)):
                        n+=1; scanned+=len(line); lines+=1
                        rem=i%(W*stride); r=rem-pass_idx*W
                        if 0<=r<W and (single is None or r==single):
                            hashes[r].update(len(line).to_bytes(8,'little')); hashes[r].update(line); counts[r]+=1; bs[r]+=len(line)
                assert n==N
    return dict(arm='shared' if shared else 'per_rank',wall_s=time.perf_counter()-t,cpu_s=time.process_time()-c,lines_scanned=lines,raw_bytes_scanned=scanned,lines_delivered=counts,bytes_delivered=bs,rank_digests=[h.hexdigest() for h in hashes])

# Prime the file cache identically; sequentially emulate ranks to measure total work, NOT parallel latency.
for f in panel:
    with closing(es._open_gz_lines(str(f))) as it: assert sum(1 for _ in itertools.islice(it,N))==N
rows=[run(a) for a in [False,True,True,False]]
for row in rows:
    for key in ['rank_digests','lines_delivered','bytes_delivered']:assert row[key]==rows[0][key]
    for key in ['raw_bytes_scanned','lines_scanned']:assert row[key]*(W if row['arm']=='shared' else 1)==rows[0][key]
print(json.dumps(dict(panel_files=len(panel),rank_count=W,prefix_lines=N,reader_has_pyarrow=es._HAS_PA,rows=rows),indent=2))
