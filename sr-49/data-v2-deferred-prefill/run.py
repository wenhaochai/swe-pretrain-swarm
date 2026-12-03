"""Start real extra workers at a modeled stage transition and probe first-request readiness."""
from collections import defaultdict,deque
import contextlib
import json
from pathlib import Path
import sys
import threading
import time
from unittest.mock import patch
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'data-ref-v2-15m/recipe'));import train as t

def trial(info,tok,tag,a,rank,defer):
    T=a.seq_len;s=t.ES.ExtraWindowStream('/data/train',tok,tag,rank=rank,world=8,seed=31337,discovered_info=info,target_T=T//2 if defer else T,n_workers=2)
    # The recorder runs under the producer's queue lock. Retain references, not copies.
    events=[]
    class Q(deque):
        def append(self,x):
            events.append((time.perf_counter(),threading.current_thread().name,x));super().append(x)
    s._win_q=Q(maxlen=s._win_q.maxlen);member_s=120.;gap=member_s*(a.extra_start_frac-a.stage1_end)
    if defer:
        assert not s.should_use_extra() and not s._threads and not events
        s.set_target_T(T)
    start=time.perf_counter();assert s.start();threads=list(s._threads)
    try:
        time.sleep(max(0,start+gap-time.perf_counter()))
        with s._lock:snapshot=list(events);length=len(s._win_q)
        assert length==len(snapshot) and length>0 and all(all(len(x)==T for x in w) for _,_,w in snapshot)
        assert not s.should_use_extra() and s.wins_popped==0;s.set_prob(1.);assert s.try_pop_window(T) is snapshot[0][2]
    finally:
        s._stop_evt.set();s.stop();assert not any(th.is_alive() for th in threads)
    by=defaultdict(list)
    for _,worker,w in snapshot:by[worker].append(w)
    times=[v-start for v,_,_ in snapshot];assert len(by)==2
    return by,dict(rank=rank,defer=defer,member_s_assumed=member_s,nominal_gap_s=gap,first_s=times[0],threshold36_s=times[35] if length>=36 else None,by_nominal_deadline=sum(v<=gap for v in times),depth_at_probe=length,by_worker={k:len(v) for k,v in by.items()},min_member_s_full=times[35]/(a.extra_start_frac-a.stage1_end) if length>=36 else None)

def main():
    root='/data/train';info=t.ES.auto_discover_subsets(root);ids,off=t.load_source_tokens(root);dec=t.SourceDecoder('/data/tokenizer/tokenizer.json')
    with patch.object(sys,'argv',['train.py','--data',root,'--out','unused']):a=t.parse()
    assert a.seq_len==32768 and a.prog_3stage and a.extra_start_frac>a.stage1_end and a.ensemble==1
    with contextlib.redirect_stdout(sys.stderr):tok=t.fit_copy_tokenizer(ids,off,dec,target_vocab=32768,fit_docs=2800,seed=0,max_mb=48,extra_gz_paths=list(info['paths'].values()))
    tag=t.ToolArgsTokenTagger(tok);rows=[];verified=[]
    for rank,order in ((2,(False,True)),(3,(True,False))):
        arms=[]
        for defer in order:
            by,row=trial(info,tok,tag,a,rank,defer);arms.append(by);rows.append(row)
        assert arms[0].keys()==arms[1].keys()
        for k in arms[0]:
            n=min(len(v[k]) for v in arms);assert n and all(np.array_equal(x,y) for w,z in zip(arms[0][k][:n],arms[1][k][:n],strict=True) for x,y in zip(w,z,strict=True));verified.append(dict(worker=k,windows=n))
    print(json.dumps(dict(rows=rows,verified=verified,scope='TRAIN only, ranks run separately, two concurrent stock workers. Both arms timed from worker launch, not trainer launch; direct and deferred compared only on shared per-worker prefixes. Proposal compared to direct T32K, not stock T16K-reset. 120 s member clock is hypothetical; no GPU/other-rank contention or real first-request timestamp.'),indent=2))

if __name__=='__main__':main()
