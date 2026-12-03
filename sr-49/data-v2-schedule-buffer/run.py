"""Measure pending document queues for fixed v2 producer schedule prefixes."""
from collections import Counter,defaultdict,deque
import hashlib
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('shared',HERE.parent/'data-v2-shared-read/run.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)

def stream(info,r):return m.es.ExtraWindowStream('/data/train',SimpleNamespace(bos_id=0,eos_id=1),None,rank=r,world=m.WORLD,discovered_info=info)

def plans(info,horizon=24):
    seq={};expected={};sizes=defaultdict(Counter)
    for r in range(m.WORLD):
        s=stream(info,r);buckets={}
        def capture(*,args,**unused):
            w,subs=args;buckets[w]=subs;return SimpleNamespace(start=lambda:None)
        with patch.object(m.es.threading,'Thread',capture):assert s.start()
        for w,subs in buckets.items():
            seq[r,w]=[subs[(r+w+i)%len(subs)] for i in range(horizon)];its={sub:s._iter_subset_docs(sub) for sub in set(subs)};expected[r,w]=[]
            for sub in seq[r,w]:
                sizes[sub][r]+=1;expected[r,w].append(hashlib.sha256(next(its[sub]).encode()).digest())
    return seq,expected,sizes

def measure(info,seq,expected,sizes,delay):
    sources={sub:m.routed(stream(info,0),sub,[counts[r] for r in range(m.WORLD)]) for sub,counts in sizes.items()};queues=defaultdict(deque);docs=Counter();byte=Counter();peak=Counter();maxbytes=maxtotal=done=tick=0;pos=Counter()
    while done<sum(map(len,seq.values())):
        for (r,w),plan in seq.items():
            i=pos[r,w]
            if i==len(plan) or (r==0 and tick%delay):continue
            sub=plan[i];q=queues[r,sub]
            if q:
                data=q.popleft();docs[r]-=1;byte[r]-=len(data)
            else:
                for dest,txt in sources[sub]:
                    data=txt.encode()
                    if dest==r:break
                    queues[dest,sub].append(data);docs[dest]+=1;byte[dest]+=len(data);peak[dest]=max(peak[dest],docs[dest]);maxbytes=max(maxbytes,sum(byte.values()));maxtotal=max(maxtotal,sum(docs.values()))
                else:raise AssertionError('required source exhausted')
            assert hashlib.sha256(data).digest()==expected[r,w][i];pos[r,w]+=1;done+=1
        tick+=1
    assert not any(docs.values()) and not any(byte.values()) and all(next(it,None) is None for it in sources.values());return dict(rank0_period=delay,verified=done,peak_by_rank=[peak[r] for r in range(m.WORLD)],peak_total_docs=maxtotal,peak_total_payload_bytes=maxbytes,cap4_suffices=max(peak.values())<=4)

def main():
    info=m.es.auto_discover_subsets('/data/train');seq,expected,sizes=plans(info);assert len(seq)==16
    print(json.dumps(dict(rows=[measure(info,seq,expected,sizes,d) for d in (1,4)],scope='Demand-driven single shared iterator per source. Known finite horizons; bytes count pending UTF-8 payload only, not process RSS. Deterministic logical interleave, not live IPC, trainer throughput or BPB.'),indent=2))

if __name__=='__main__':main()
