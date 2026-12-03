"""Observe actual queue hits under an explicit, modeled extra-row demand clock."""
import importlib.util
import json
from pathlib import Path
import sys
import time
from unittest.mock import patch
import numpy as np

HERE=Path(__file__).resolve().parent

def load(name,file):
    spec=importlib.util.spec_from_file_location(name,file);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m

h=load('eight',HERE.parent/'data-v2-prefill-eight/run.py');t=h.t

def worker(pipe,path,rank,max_queue=40):
    info,plan=pipe.recv();tok=t.M.CopyTikTok.load(path);tag=t.ToolArgsTokenTagger(tok);T=32768
    s=t.ES.ExtraWindowStream('/data/train',tok,tag,rank=rank,world=8,seed=31337,discovered_info=info,target_T=T//2,n_workers=2,max_queue=max_queue)
    expected=np.random.default_rng(31337+7919*(rank+1));requests=hits=args=0;depths=[];lags=[];first=None
    pipe.send('ready');start=pipe.recv();time.sleep(max(0,start-time.monotonic()));s.set_target_T(T);assert s.start();threads=list(s._threads)
    try:
        for offset,p in plan:
            deadline=start+offset;time.sleep(max(0,deadline-time.monotonic()));lags.append(time.monotonic()-deadline);s.set_prob(p);draw=s.should_use_extra();assert draw==(p>0 and expected.random()<p)
            if not draw:continue
            requests+=1
            with s._lock:depths.append(len(s._win_q))
            w=s.try_pop_window(T)
            if first is None:first=offset
            if w is not None:
                ids,c,e=w;assert len(ids)==len(c)==len(e)==T;hits+=1
                _,cat,v=t.build_dense_targets(ids[None,:],c[None,:],e[None,:],tok.eos_id);args+=int((v&np.isin(cat,[6,7])).sum())
    finally:
        s._stop_evt.set();s.stop()
        for th in threads:th.join(10);assert not th.is_alive()
    assert hits==s.wins_popped and requests-hits==s.wins_missed and requests>0 and s.wins_produced-hits==len(s._win_q)
    pipe.send(dict(rank=rank,requests=requests,hits=hits,misses=s.wins_missed,args=args,first_request_offset_s=first,min_request_depth=min(depths),max_lateness_s=max(lags),produced=s.wins_produced));pipe.close()

def schedule_plan():
    source=(HERE.parent/'data-ref-v2-15m/recipe/train.py').read_bytes();at=load('schedule_check',HERE.parent/'data-native-heavy-15m/check.py').schedule(source)
    with patch.object(sys,'argv',['train.py','--data','/data/train','--out','unused']):a=t.parse()
    assert a.batch==8 and a.stage3_double_batch<=0 and a.mlp_dim>2048 and a.ensemble==1
    member=120.;dt=.433;plan=[];i=0
    while True:
        f=a.stage1_end+i*dt/member;p,stop=at(f)
        if stop:break
        plan.append((i*dt,p));i+=1
    return plan,dt,member

def main():
    plan,dt,member=schedule_plan();rows=h.launch(worker,plan);assert [x['rank'] for x in rows]==list(range(8));tot={k:sum(x[k] for x in rows) for k in ('requests','hits','misses','args')}
    print(json.dumps(dict(rows=rows,totals=tot,step_s=dt,member_s=member,row_opportunities=len(plan)*8,expected_requests=8*sum(p for _,p in plan),scope='8 CPU rank processes, real producers/queues, deferred T32K launch, no initial stock T16K discard. One modeled row/rank every .433s, p from trusted v2 schedule refreshed each tick rather than trainer sync points. Independent stock rank RNGs, seed zero. No StageLoader ring, optimizer, exclusions, GPU workload or Dev BPB.'),indent=2))

if __name__=='__main__':main()
