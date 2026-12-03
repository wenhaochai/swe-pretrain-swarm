"""First-pass threaded transport experiment; each rank may detach exactly once."""
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from threading import Condition, Event
from time import monotonic
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'data-v2-shared-read'))
from check import closing,compare,es,islice,json,patch,sha256,SimpleNamespace


def run(info,sub,expected):
    qs=[deque() for _ in range(8)]; sent=[0]*8; detached=set(); cv=Condition(); release=Event(); stop=Event(); orig=es._open_gz_lines; reads=[]; peak=0
    streams=[es.ExtraWindowStream('/data/train',SimpleNamespace(bos_id=0,eos_id=1),None,rank=i,world=8,discovered_info=info) for i in range(8)]
    def counted(path):
        n=0
        try:
            with closing(orig(path)) as g:
                for raw in g:
                    n+=len(raw);yield raw
        finally:
            with cv:reads.append(n)
    def produce():
        nonlocal peak
        s=streams[0]; mod=8*(s.lang_sorted_stride if sub in s._lang_sorted_subs else 1)
        with closing(counted(info['paths'][sub])) as g:
            for j,raw in enumerate(g):
                if stop.is_set():return
                i=j%mod
                if i>=8 or i in detached or sent[i]==8:continue
                if not es._fast_accept_raw_line(raw,s.require_res1,s.require_think,s.require_tool_call):continue
                try:obj=json.loads(raw)
                except (ValueError,UnicodeError):continue
                if s.require_res1 and obj.get('resolved') not in (1,True):continue
                text=obj.get('text');
                if not text or len(text)<256:continue
                if sub in s._strip_stub_subs:text=es._strip_trailing_empty_args_turn(text)
                if s.require_think and '<think>' not in text or s.require_tool_call and '<tool_call>' not in text:continue
                with cv:
                    if len(qs[i])==2:detached.add(i)
                    else:qs[i].append(text);sent[i]+=1;peak=max(peak,len(qs[i]))
                    cv.notify_all()
                if all(i in detached or sent[i]==8 for i in range(8)):return
        raise RuntimeError('first pass exhausted')
    def consume(i):
        result=[]
        if not i:assert release.wait(120)
        while len(result)<8:
            with cv:
                assert cv.wait_for(lambda:qs[i] or i in detached or stop.is_set(),timeout=120)
                if stop.is_set():return result
                if not qs[i]:break
                text=qs[i].popleft()
            result.append(sha256(text.encode()).digest())
        if len(result)<8:
            assert len(result)==sent[i] and i in detached
            with closing(streams[i]._iter_subset_docs(sub)) as it:
                result.extend(sha256(t.encode()).digest() for t in islice(it,len(result),8))
        return result
    with patch.object(es,'_open_gz_lines',counted),ThreadPoolExecutor(max_workers=9) as pool:
        fs=[pool.submit(consume,i) for i in range(8)]; prod=pool.submit(produce)
        try:
            for i in range(1,8):assert fs[i].result(timeout=120)==expected[i]
            assert not fs[0].done() and 0 in detached;release.set();assert fs[0].result(timeout=120)==expected[0];prod.result(timeout=120)
        finally:
            stop.set();release.set();
            with cv:cv.notify_all()
        t=monotonic()
    shutdown=monotonic()-t;assert shutdown<2 and peak<=2 and len(reads)==1+len(detached)
    return dict(detached=sorted(detached),sent=sent,max_queue_records=peak,shutdown_s=shutdown,opens=len(reads),line_bytes=sum(reads))


if __name__=='__main__':
    info=es.auto_discover_subsets('/data/train');subs=sorted(info['weights'],key=lambda x:(-x[1],x[0]))[:2];assert len(subs)==2
    for j,(sub,_) in enumerate(subs):
        expected,stock=compare(info,sub,False);r=run(info,sub,expected);ratio=r['line_bytes']/stock['logical_line_bytes'];print(json.dumps(dict(panel=j,stock_bytes=stock['logical_line_bytes'],ratio=ratio,passed=ratio<=.5,**r)),flush=True)
