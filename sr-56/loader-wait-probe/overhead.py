"""Ready-queue baseline: one consumer, all items already queued, no producer."""
from pathlib import Path
from queue import Queue
from statistics import median
from time import perf_counter_ns
import json
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from ready_wait import ReadyWait
rows=[];n=40000
for i in range(10):
    row=[None,None]
    for k in ((0,1) if i%2==0 else (1,0)):
        q=Queue(); probe=ReadyWait()
        for j in range(n):q.put(j)
        start=perf_counter_ns()
        if k:
            for j in range(n):last=probe.get(q)
        else:
            for j in range(n):last=q.get()
        row[k]=(perf_counter_ns()-start)/n
        assert last==n-1 and q.empty() and probe.count==n*k
    rows.append(row)
print(json.dumps(dict(ns_per_get=rows,median_paired_added_ns=median(y-x for x,y in rows))))
