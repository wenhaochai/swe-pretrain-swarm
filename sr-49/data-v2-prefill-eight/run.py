"""Synchronized CPU-only eight-rank T32K prefill, with an absolute release clock."""
from collections import deque
import contextlib
import json
import multiprocessing as mp
from pathlib import Path
import sys
import tempfile
import threading
import time
from unittest.mock import patch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'data-ref-v2-15m/recipe'));import train as t

def worker(pipe,path,rank):
    info,gap=pipe.recv();tok=t.M.CopyTikTok.load(path);tag=t.ToolArgsTokenTagger(tok);T=32768
    s=t.ES.ExtraWindowStream('/data/train',tok,tag,rank=rank,world=8,seed=31337,discovered_info=info,target_T=T//2,n_workers=2)
    times=[];full=threading.Event()
    class Q(deque):
        def append(self,w):
            assert all(len(x)==T for x in w);super().append(w);times.append(time.monotonic())
            if len(times)==36:full.set()
    s._win_q=Q(maxlen=40);assert not s.should_use_extra() and not s._threads;pipe.send('ready');start=pipe.recv();time.sleep(max(0,start-time.monotonic()));s.set_target_T(T);assert s.start();threads=list(s._threads)
    try:
        reached=full.wait(max(0,start+120-time.monotonic()))
        with s._lock:stamps=list(times);depth=len(s._win_q)
        assert depth==len(stamps) and s.wins_popped==0 and stamps
        assert s.try_pop_window(T) is not None
    finally:
        s._stop_evt.set();s.stop()
        for th in threads:th.join(10);assert not th.is_alive()
    elapsed=[v-start for v in stamps];pipe.send(dict(rank=rank,first_s=elapsed[0],full_s=elapsed[35] if reached else None,ready_at_gap=sum(v<=gap for v in elapsed),snapshot_depth=depth));pipe.close()

def launch(fn,payload):
    root='/data/train'
    ctx=mp.get_context('fork');channels=[ctx.Pipe() for _ in range(8)];procs=[]
    with tempfile.TemporaryDirectory() as d:
        path=str(Path(d)/'runtime-tok.json')
        try:
            # Fork before tokenization, discovery, or any producer threads start.
            for r,(_,ch) in enumerate(channels):
                p=ctx.Process(target=fn,args=(ch,path,r));p.start();procs.append(p)
            info=t.ES.auto_discover_subsets(root);ids,off=t.load_source_tokens(root);dec=t.SourceDecoder('/data/tokenizer/tokenizer.json')
            with contextlib.redirect_stdout(sys.stderr):tok=t.fit_copy_tokenizer(ids,off,dec,target_vocab=32768,fit_docs=2800,seed=0,max_mb=48,extra_gz_paths=list(info['paths'].values()))
            tok.save(path)
            for ch,_ in channels:ch.send((info,payload))
            for ch,_ in channels:assert ch.poll(100) and ch.recv()=='ready'
            start=time.monotonic()+1
            for ch,_ in channels:ch.send(start)
            rows=[]
            for ch,_ in channels:assert ch.poll(160);rows.append(ch.recv())
            for p in procs:p.join(10);assert p.exitcode==0
        finally:
            for p in procs:
                if p.is_alive():p.terminate();p.join()
            for ch,other in channels:ch.close();other.close()
    return rows

def main():
    root='/data/train'
    with patch.object(sys,'argv',['train.py','--data',root,'--out','unused']):a=t.parse()
    assert a.seq_len==32768 and a.extra_workers==2;frac=a.extra_start_frac-a.stage1_end;gap=120.*frac
    rows=launch(worker,gap)
    assert [x['rank'] for x in rows]==list(range(8));fs=[x['full_s'] for x in rows];worst=max(fs) if None not in fs else None
    print(json.dumps(dict(rows=rows,gap_s=gap,full_by_gap=sum(x['ready_at_gap']>=36 for x in rows),nonempty_by_gap=sum(x['ready_at_gap']>0 for x in rows),worst_full_s=worst,implied_member_s=worst/frac if worst is not None else None,scope='One CPU node, 8 rank processes x 2 workers simultaneously, common monotonic deadline; no pops before 36-window snapshot or timeout. Native TRAIN model workload, holdout exclusions, trainer sync delays and GPUs absent. 120s member budget hypothetical.'),indent=2))

if __name__=='__main__':main()
