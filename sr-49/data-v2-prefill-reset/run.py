"""Measure saturated startup queues before the default first nonzero request phase."""
import contextlib
import json
from pathlib import Path
import sys
import threading
import time
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'data-ref-v2-15m/recipe'));import train as t

def trial(info,tok,tag,a,rank,direct):
    T=a.seq_len;initial=T if direct else T//2
    s=t.ES.ExtraWindowStream('/data/train',tok,tag,rank=rank,world=8,seed=31337,discovered_info=info,target_T=initial,n_workers=a.extra_workers,lang_sorted_stride=a.extra_stride)
    # Intercept only the producer's full-queue sleep. Freeze both workers AFTER
    # their in-flight documents finish, so snapshots/clears cannot race appends.
    phase=[0];cond=threading.Condition();parked=set();leave=[threading.Event(),threading.Event()]
    def park(seconds):
        assert seconds==.02
        with cond:
            i=phase[0];parked.add((i,threading.get_ident()));cond.notify_all()
        assert leave[i].wait(120)
    def fill(i,length):
        with cond:assert cond.wait_for(lambda:sum(p==i for p,_ in parked)==a.extra_workers,timeout=110)
        wall=time.perf_counter()-start;cpu=time.process_time()-cstart
        with s._lock:queue=list(s._win_q)
        assert len(queue)>=36 and all(len(x)==length for w in queue for x in w)
        return queue,dict(wall_s=wall,process_cpu_s=cpu,queued=len(queue),payload_bytes=sum(x.nbytes for w in queue for x in w),read=s.docs_read,kept=s.docs_kept,produced=s.wins_produced)
    with patch.object(t.ES,'time',SimpleNamespace(sleep=park)):
        cstart=time.process_time();start=time.perf_counter();assert s.start();threads=list(s._threads);s.set_prob(0.0)
        try:
            before,first=fill(0,initial);assert not s.should_use_extra() and s.wins_popped==0
            s.set_target_T(T)
            with s._lock:after=list(s._win_q)
            if direct:assert all(x is y for x,y in zip(before,after,strict=True));ready=first
            else:
                assert not after
                with cond:phase[0]=1;leave[0].set()
                after,ready=fill(1,T)
            assert len(after)>=36 and s.wins_popped==0
            s.set_prob(1.0);assert s.should_use_extra();w=s.try_pop_window(T);assert w is after[0] and s.wins_popped==1
        finally:
            s._stop_evt.set()
            for e in leave:e.set()
            s.stop();assert not any(th.is_alive() for th in threads)
    def args(w):
        ids,c,e=w;_,cat,v=t.build_dense_targets(ids[None,:],c[None,:],e[None,:],tok.eos_id);return int((v&np.isin(cat,[6,7])).sum())
    return dict(rank=rank,direct=direct,first=first,ready=ready,discard_windows=0 if direct else len(before),discard_arg_targets=0 if direct else sum(map(args,before)),ready_arg_targets=sum(map(args,after)))

def main():
    root='/data/train'
    with patch.object(sys,'argv',['train.py','--data',root,'--out','unused']):a=t.parse()
    assert a.prog_3stage and a.seq_len==32768 and a.stage1_end<a.extra_start_frac<a.stage2_end and a.extra_workers==2
    info=t.ES.auto_discover_subsets(root);ids,off=t.load_source_tokens(root);dec=t.SourceDecoder('/data/tokenizer/tokenizer.json')
    with contextlib.redirect_stdout(sys.stderr):tok=t.fit_copy_tokenizer(ids,off,dec,target_vocab=32768,fit_docs=2800,seed=0,max_mb=48,extra_gz_paths=list(info['paths'].values()))
    tag=t.ToolArgsTokenTagger(tok);rows=[trial(info,tok,tag,a,r,mode) for r,order in ((0,(False,True)),(1,(True,False))) for mode in order]
    print(json.dumps(dict(rows=rows,stage1_end=a.stage1_end,extra_start=a.extra_start_frac,scope='Two concurrent stock workers per rank, no trainer or exclusion list. Saturate queue before switch; timings to ready queue include startup and synchronized handoff, not training latency. Direct T32K starts on earlier docs, so not equivalent training data.'),indent=2))

if __name__=='__main__':main()
