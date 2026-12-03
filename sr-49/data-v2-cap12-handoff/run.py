"""Exercise staged capacity under live length reset, not deferred startup."""
import ast
from collections import Counter,deque
import importlib.util
import json
from pathlib import Path
import time
import numpy as np

HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('small',HERE.parent/'data-v2-small-queue/run.py');q=importlib.util.module_from_spec(spec);spec.loader.exec_module(q);d=q.d;t=d.t

def worker(pipe,path,rank):
    info,(cap,first_stage,plan)=pipe.recv();tok=t.M.CopyTikTok.load(path);tag=t.ToolArgsTokenTagger(tok);T=32768
    s=t.ES.ExtraWindowStream('/data/train',tok,tag,rank=rank,world=8,seed=31337,discovered_info=info,target_T=T//2,n_workers=2,max_queue=cap)
    cleared=Counter();removed=Counter();evicted=Counter()
    class Q(deque):
        def clear(self):cleared.update(len(w[0]) for w in self);super().clear()
        def popleft(self):
            w=super().popleft();removed[len(w[0])]+=1;return w
        def append(self,w):
            if len(self)==self.maxlen:evicted[len(self[0][0])]+=1
            super().append(w)
    s._win_q=Q(maxlen=cap);pipe.send('ready');start=pipe.recv();time.sleep(max(0,start-time.monotonic()));assert s.start();threads=list(s._threads);requests=args=0;depths=[];lags=[]
    try:
        switch=start+first_stage;time.sleep(max(0,switch-time.monotonic()));assert s.wins_popped==0;s.set_target_T(T)
        for offset,p in plan:
            deadline=switch+offset;time.sleep(max(0,deadline-time.monotonic()));lags.append(time.monotonic()-deadline);s.set_prob(p)
            if not s.should_use_extra():continue
            requests+=1
            with s._lock:depths.append(len(s._win_q))
            w=s.try_pop_window(T)
            if w is not None:
                ids,c,e=w;assert len(ids)==len(c)==len(e)==T;_,cat,v=t.build_dense_targets(ids[None,:],c[None,:],e[None,:],tok.eos_id);args+=int((v&np.isin(cat,[6,7])).sum())
    finally:
        s._stop_evt.set();s.stop()
        for th in threads:th.join(10);assert not th.is_alive()
    tail=len(s._win_q);assert cleared[T]==0 and removed[T]==s.wins_popped and requests==s.wins_popped+s.wins_missed and s.wins_produced==sum(cleared.values())+sum(removed.values())+sum(evicted.values())+tail
    pipe.send(dict(rank=rank,requests=requests,hits=s.wins_popped,misses=s.wins_missed,args=args,produced=s.wins_produced,cleared16=cleared[T//2],stale16=removed[T//2],evicted=sum(evicted.values()),tail=tail,min_request_depth=min(depths),max_lateness_s=max(lags)));pipe.close()

def main():
    candidate=HERE.parent/'data-v2-cap12-15m/recipe';assert (candidate/'extra_stream.py').read_bytes()==Path(t.ES.__file__).read_bytes();tree=ast.parse((candidate/'train.py').read_bytes());calls=[n for n in ast.walk(tree) if isinstance(n,ast.Call) and ast.unparse(n.func)=='ES.ExtraWindowStream'];assert len(calls)==1;cap=next(ast.literal_eval(k.value) for k in calls[0].keywords if k.arg=='max_queue');assert cap==12
    plan,dt,member=d.schedule_plan();end=next(ast.literal_eval(k.value) for n in ast.walk(tree) if isinstance(n,ast.Call) and n.args and isinstance(n.args[0],ast.Constant) and n.args[0].value=='--stage1_end' for k in n.keywords if k.arg=='default');first_stage=member*end
    rows=d.h.launch(worker,(cap,first_stage,plan));old=json.loads((q.HERE/'results.json').read_text());assert [(r['rank'],r['requests']) for r in rows]==[(r['rank'],r['requests']) for r in old['rows']];keys=('requests','hits','misses','args','produced','cleared16','stale16','evicted','tail');totals={k:sum(r[k] for r in rows) for k in keys}
    print(json.dumps(dict(rows=rows,totals=totals,cap=cap,first_stage_s=first_stage,minimum_depth=min(r['min_request_depth'] for r in rows),deferred=old['small'],scope='Live 16K start and 32K reset at modeled 120s member fraction .12. Stock producers/seeded demand, no trainer or holdout exclusions. Accounting distinguishes cleared, stale popped, evicted, delivered, remaining. No GPU speed or BPB claim.'),indent=2))

if __name__=='__main__':main()
