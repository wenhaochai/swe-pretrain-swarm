"""Measure line bytes including lazy independent replay after a rank hits the cap."""
from collections import Counter,defaultdict,deque
import hashlib
import importlib.util
import json
from pathlib import Path
from unittest.mock import patch

HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('plan',HERE.parent/'data-v2-schedule-buffer/run.py');p=importlib.util.module_from_spec(spec);spec.loader.exec_module(p);m=p.m

def run(info,seq,expected,sizes,period,cap,counts,source_only=False):
    sources={s:m.routed(p.stream(info,0),s,[v[r] for r in range(m.WORLD)]) for s,v in sizes.items()};queues=defaultdict(deque);depth=Counter();peak=0;pos=Counter();used=Counter();det=set();readers={};tick=done=dropped=replay_bytes=0
    while done<sum(map(len,seq.values())):
        for (r,w),plan in seq.items():
            i=pos[r,w]
            if i==len(plan) or (r==0 and tick%period):continue
            s=plan[i];k=(r,s)
            if (k if source_only else r) in det:
                start=counts['bytes']
                if k not in readers:
                    readers[k]=p.stream(info,r)._iter_subset_docs(s)
                    for _ in range(used[k]):next(readers[k])
                data=next(readers[k]).encode();replay_bytes+=counts['bytes']-start
            elif queues[k]:data=queues[k].popleft();depth[r]-=1
            else:
                for dest,txt in sources[s]:
                    if dest==r:data=txt.encode();break
                    key=(dest,s) if source_only else dest
                    if key in det:continue
                    if cap is not None and depth[dest]==cap:
                        det.add(key)
                        for sub in ([s] if source_only else sizes):
                            q=queues[dest,sub];depth[dest]-=len(q);dropped+=len(q);q.clear()
                        continue
                    queues[dest,s].append(txt.encode());depth[dest]+=1;peak=max(peak,depth[dest])
                else:raise AssertionError('source exhausted')
            assert hashlib.sha256(data).digest()==expected[r,w][i];used[k]+=1;pos[r,w]+=1;done+=1
        tick+=1
    assert not any(depth.values()) and (cap is None or peak<=cap)
    return dict(period=period,cap=cap,detached=len(det),discarded=dropped,peak=peak,verified=done,total_bytes=counts['bytes'],fallback_bytes=replay_bytes)

def main():
    info=m.es.auto_discover_subsets('/data/train');op=m.es._open_gz_lines;counts=Counter()
    def lines(path):
        for raw in op(path):counts['bytes']+=len(raw);yield raw
    with patch.object(m.es,'_open_gz_lines',lines):
        seq,exp,sizes=p.plans(info);stock=counts['bytes'];rows=[];old=json.loads((p.HERE/'results.json').read_text())['rows']
        for period,ref in zip((1,4),old,strict=True):
            for cap in (None,4,16):
                counts.clear();r=run(info,seq,exp,sizes,period,cap,counts);assert r['verified']==ref['verified']==384
                if cap is None:assert r['peak']==max(ref['peak_by_rank']) and not r['detached']
                rows.append(r)
    print(json.dumps(dict(stock_bytes=stock,rows=rows,scope='Measured decompressed line bytes, not disk IO. Fixed 24-doc prefixes per worker, artificial interleave, no cross-process transport, throughput or BPB.'),indent=2))

if __name__=='__main__':main()
