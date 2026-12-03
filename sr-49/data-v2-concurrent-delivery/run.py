"""Time concurrent stock readers vs a shared reader including payload IPC."""
from collections import Counter,defaultdict,deque
from concurrent.futures import ThreadPoolExecutor
import hashlib
import importlib.util
import json
import multiprocessing as mp
from pathlib import Path
from time import perf_counter

HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('plan',HERE.parent/'data-v2-schedule-buffer/run.py');p=importlib.util.module_from_spec(spec);spec.loader.exec_module(p);m=p.m

def worker(pipe,gate,info,r,plans,shared):
    pipe.send('ready');gate.wait()
    def read(plan):
        s=p.stream(info,r);its={sub:s._iter_subset_docs(sub) for sub in set(plan)}
        return [hashlib.sha256(next(its[sub]).encode()).digest() for sub in plan]
    if shared:
        out=[[],[]]
        for _ in range(len(plans[0])):
            for w in range(2):out[w].append(hashlib.sha256(pipe.recv_bytes()).digest())
    else:
        with ThreadPoolExecutor(2) as pool:out=list(pool.map(read,plans))
    pipe.send(out);pipe.close()

def trial(info,seq,exp,sizes,shared):
    ctx=mp.get_context('fork');gate=ctx.Event();channels=[ctx.Pipe() for _ in range(m.WORLD)];procs=[];peak=0
    try:
        for r,(_,child) in enumerate(channels):
            proc=ctx.Process(target=worker,args=(child,gate,info,r,[seq[r,w] for w in range(2)],shared));proc.start();procs.append(proc)
        for end,_ in channels:assert end.poll(30) and end.recv()=='ready'
        start=perf_counter();gate.set()
        if shared:
            src={s:m.routed(p.stream(info,0),s,[c[r] for r in range(m.WORLD)]) for s,c in sizes.items()};q=defaultdict(deque);depth=Counter()
            for i in range(len(seq[0,0])):
                for (r,w),plan in seq.items():
                    sub=plan[i];buf=q[r,sub]
                    if buf:data=buf.popleft();depth[r]-=1
                    else:
                        for dest,txt in src[sub]:
                            data=txt.encode()
                            if dest==r:break
                            q[dest,sub].append(data);depth[dest]+=1;peak=max(peak,depth[dest]);assert peak<=16
                        else:raise AssertionError('missing document')
                    channels[r][0].send_bytes(data)
            assert not any(depth.values())
        result=[]
        for end,_ in channels:assert end.poll(120);result.append(end.recv())
        elapsed=perf_counter()-start
        assert all(result[r][w]==expected for (r,w),expected in exp.items())
        for proc in procs:proc.join(10);assert proc.exitcode==0
        return dict(shared=shared,seconds=elapsed,peak_buffer=peak if shared else None,verified=sum(map(len,exp.values())))
    finally:
        for proc in procs:
            if proc.is_alive():proc.terminate();proc.join()
        for a,b in channels:a.close();b.close()

def main():
    info=m.es.auto_discover_subsets('/data/train');seq,exp,sizes=p.plans(info);rows=[trial(info,seq,exp,sizes,s) for s in (False,True,True,False)];ratios=[rows[b]['seconds']/rows[a]['seconds'] for a,b in [(0,1),(3,2)]]
    print(json.dumps(dict(rows=rows,ratios=ratios,gate=max(ratios)<1,scope='CPU release-to-final-digest receipt, warm prefix, no discovery/process launch, tokenizer, packing or GPU work in timer. Includes text transfer for shared arm. No trainer speed or BPB claim.'),indent=2))

if __name__=='__main__':main()
