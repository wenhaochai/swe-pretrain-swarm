"""Bounded, acknowledged document delivery to eight separate local processes."""
import hashlib
import importlib.util
import json
import multiprocessing as mp
from pathlib import Path
from time import perf_counter,sleep
from types import SimpleNamespace

HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('shared',HERE.parent/'data-v2-shared-read/run.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)

def consumer(pipe,gate,n):
    if gate is not None:gate.recv_bytes()
    for _ in range(n):pipe.send_bytes(hashlib.sha256(pipe.recv_bytes()).digest())
    pipe.close()

def run(info,expected,cap):
    world=m.WORLD;n=len(expected[0]);ctx=mp.get_context('fork');channels=[ctx.Pipe() for _ in range(world)];gate,release=ctx.Pipe(False);procs=[]
    for i,(_,child) in enumerate(channels):
        p=ctx.Process(target=consumer,args=(child,gate if i==0 else None,n));p.start();procs.append(p)
    ends=[q for q,_ in channels];sent=[0]*world;acks=[0]*world;max_out=[0]*world;stall=None
    def ack(i):
        assert ends[i].poll(30) and ends[i].recv_bytes()==expected[i][acks[i]];acks[i]+=1
    try:
        for sub,_ in info['weights']:
            s=m.es.ExtraWindowStream('/data/train',SimpleNamespace(bos_id=0,eos_id=1),None,rank=0,world=world,discovered_info=info)
            for i,txt in m.routed(s,sub):
                if sent[i]-acks[i]==cap:
                    if i==0 and stall is None:
                        start=perf_counter();before=sent.copy();assert not ends[0].poll(.25);release.send_bytes(b'go');ack(0)
                        stall=dict(sent_at_stall=before,other_docs_unsent=sum(n-x for x in before[1:]),pause_to_ack_s=perf_counter()-start)
                    else:ack(i)
                # Sending the actual large document over a synchronous pipe to a paused
                # consumer would block before consuming its logical credits. A feeder
                # thread below handles this; credits bound queued and in-flight docs.
                feeders[i].submit(ends[i].send_bytes,txt.encode());sent[i]+=1;max_out[i]=max(max_out[i],sent[i]-acks[i]);assert max_out[i]<=cap
        for i in range(world):
            while acks[i]<sent[i]:ack(i)
        for p in procs:p.join(10);assert p.exitcode==0
        assert sent==acks==[n]*world and stall and stall['other_docs_unsent']>0
        return dict(capacity=cap,peak_outstanding=max_out,verified_docs=sum(acks),**stall)
    finally:
        for p in procs:
            if p.is_alive():p.terminate();p.join()
        for a,b in channels:a.close();b.close()
        gate.close();release.close()

def main():
    global feeders
    from concurrent.futures import ThreadPoolExecutor
    info=m.es.auto_discover_subsets('/data/train');ref,c=m.trial(info,'stock');expected=[[hashlib.sha256(txt.encode()).digest() for groups in ref for txt in groups[i]] for i in range(m.WORLD)];del ref
    rows=[]
    for cap in (1,4):
        feeders=[ThreadPoolExecutor(max_workers=1) for _ in expected]
        try:rows.append(run(info,expected,cap))
        finally:
            for f in feeders:f.shutdown()
    print(json.dumps(dict(stock_docs=c['kept'],rows=rows,scope='TCP-free local pipes with per-document credits. Synthetic rank-zero pause at startup, serial source order, no GPU/production contention. No document or fingerprint saved.'),indent=2))

if __name__=='__main__':main()
