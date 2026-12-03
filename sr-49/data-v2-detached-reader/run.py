"""Detach the stalled rank, finish fast ranks, then resume by independent replay."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from itertools import islice
import hashlib
import importlib.util
import json
import multiprocessing as mp
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('bounded',HERE.parent/'data-v2-bounded-ipc/run.py');b=importlib.util.module_from_spec(spec);spec.loader.exec_module(b);m=b.m

def stream(info,i):return m.es.ExtraWindowStream('/data/train',SimpleNamespace(bos_id=0,eos_id=1),None,rank=i,world=m.WORLD,discovered_info=info)

def fallback(pipe,gate,info):
    cursor=gate.recv();prefix=sum(cursor);counter=Counter();op=m.es._open_gz_lines
    def counted(path):
        for raw in op(path):counter['bytes']+=len(raw);yield raw
    for _ in range(prefix):pipe.send_bytes(hashlib.sha256(pipe.recv_bytes()).digest())
    with patch.object(m.es,'_open_gz_lines',counted):
        s=stream(info,0)
        for (sub,_),skip in zip(info['weights'],cursor,strict=True):
            if skip==m.DOCS:continue
            for txt in islice(s._iter_subset_docs(sub),skip,m.DOCS):pipe.send_bytes(hashlib.sha256(txt.encode()).digest())
    pipe.send(dict(counter));pipe.close()

def run(info,expected,cap):
    n=len(expected[0]);ctx=mp.get_context('fork');channels=[ctx.Pipe() for _ in expected];gate,release=ctx.Pipe(False);procs=[]
    for i,(_,child) in enumerate(channels):
        p=ctx.Process(target=b.consumer if i else fallback,args=(child,None,n) if i else (child,gate,info));p.start();procs.append(p)
    ends=[a for a,_ in channels];sent=[0]*m.WORLD;acks=[0]*m.WORLD;cursor=[0]*len(info['weights']);detached=False;counter=Counter();op=m.es._open_gz_lines
    def counted(path):
        for raw in op(path):counter['bytes']+=len(raw);yield raw
    def ack(i):
        assert ends[i].poll(30) and ends[i].recv_bytes()==expected[i][acks[i]];acks[i]+=1
    feeders=[ThreadPoolExecutor(1) for _ in expected];pending=[[] for _ in expected]
    try:
        with patch.object(m.es,'_open_gz_lines',counted):
            for j,(sub,_) in enumerate(info['weights']):
                for i,txt in m.routed(stream(info,0),sub):
                    if not i and detached:continue
                    if sent[i]-acks[i]==cap:
                        if not i and not ends[i].poll():detached=True;continue
                        ack(i)
                    pending[i].append(feeders[i].submit(ends[i].send_bytes,txt.encode()));sent[i]+=1
                    if not i:cursor[j]+=1
                    assert sent[i]-acks[i]<=cap
        for i in range(1,m.WORLD):
            while acks[i]<n:ack(i)
        fast=sum(acks[1:]);assert detached and fast==(m.WORLD-1)*n and acks[0]==0 and sum(cursor)==cap
        release.send(cursor)
        while acks[0]<n:ack(0)
        assert ends[0].poll(30);replay=ends[0].recv()['bytes']
        for futures in pending:
            for f in futures:f.result(10)
        for p in procs:p.join(10);assert p.exitcode==0
        return dict(cap=cap,fast_verified_before_release=fast,prefix_sent=cap,reconstructed=n-cap,verified=sum(acks),shared_bytes=counter['bytes'],fallback_bytes=replay,total_bytes=counter['bytes']+replay)
    finally:
        for p in procs:
            if p.is_alive():p.terminate();p.join()
        for a,c in channels:a.close();c.close()
        for pool in feeders:pool.shutdown()
        gate.close();release.close()

def main():
    info=m.es.auto_discover_subsets('/data/train');ref,stock=m.trial(info,'stock');expected=[[hashlib.sha256(txt.encode()).digest() for groups in ref for txt in groups[i]] for i in range(m.WORLD)];del ref
    old=json.loads((HERE.parent/'data-v2-shared-read/results.json').read_text())['rows'];assert stock['bytes']==old[0]['bytes'];rows=[run(info,expected,cap) for cap in (1,4)];assert all(r['shared_bytes']==old[1]['bytes'] and r['verified']==stock['kept'] for r in rows)
    print(json.dumps(dict(stock_bytes=stock['bytes'],rows=rows,scope='Synthetic startup stall and fixed prefixes with no IPC failure, no GPU. Shared scan still parses and discards detached-rank documents. Decompressed line bytes, not disk traffic or step time.'),indent=2))

if __name__=='__main__':main()
