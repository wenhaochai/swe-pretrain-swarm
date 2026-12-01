"""One fresh eight-rank CPU pre-CUDA setup. No monkeypatches to either recipe."""
import hashlib
import json
import multiprocessing as mp
import os
import resource
from pathlib import Path
import sys
import tempfile
import time
from types import SimpleNamespace

import numpy as np

sys.path[:0] = [sys.argv[1], '/task']
import train as recipe


def digest(a):
    return hashlib.sha256(memoryview(np.ascontiguousarray(a)).cast('B')).hexdigest()


def rank_main(rank, args, gate, results):
    try:
        _rank(rank, args, gate, results)
    except BaseException:
        gate.abort()
        results.put(None)
        raise


def _rank(rank, args, gate, results):
    gate.wait(300)
    start=time.perf_counter(); out=recipe.run_pre_cuda_fused_setup(args,rank,8,time.time())
    wall=time.perf_counter()-start
    peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    gate.wait(1800)  # don't verify arrays while a straggler is still timed
    arrays=tuple(digest(a) for a in out[6:12]); info=out[-1]
    assert info['workers']==4 and info['n_docs']==800
    extra=None
    if rank==0:
        out[13].close()
        tokenizer = json.loads((Path(args.out)/'custom_tok.json').read_bytes())
        assert tokenizer['vocab_size'] == 32768
        extra=(hashlib.sha256((Path(args.out)/'custom_tok.json').read_bytes()).hexdigest(),
               hashlib.sha256(json.dumps(out[12],ensure_ascii=True).encode()).hexdigest())
    results.put((rank,wall,arrays,extra,out[-2],info['tok_fit_s'],info['retok_s'],len(out[6]),peak))


def main():
    os.sched_setaffinity(0, sorted(os.sched_getaffinity(0))[:6])
    ctx=mp.get_context('fork'); gate=ctx.Barrier(8); q=ctx.Queue()
    with tempfile.TemporaryDirectory() as temp:
        # Trigger the parent's fixed count smoke path in both arms: 10 * 8 * 10 docs.
        args=SimpleNamespace(data='/data',out=temp,meta_timeout_s=300,dyn_eval=0,ptr_enable=0,ema_enable=0,
                             target_vocab=32768,tok_fit_docs=2800,seed=0,tok_fit_slice_toks=4096,
                             tok_fit_max_mb=48,tok_fit_tc_frac=.1,max_steps=10,seq_len=256,batch=8)
        ps=[ctx.Process(target=rank_main,args=(rank,args,gate,q)) for rank in range(8)]
        for p in ps:p.start()
        try:
            rows=[]
            for p in ps:
                row=q.get(timeout=2400)
                if row is None: raise RuntimeError("setup rank failed")
                rows.append(row)
            rows.sort()
            for p in ps:p.join(30); assert p.exitcode==0
        finally:
            for p in ps:
                if p.is_alive():p.terminate();p.join()
        assert all(row[2]==rows[0][2] and row[4:8]==rows[0][4:8] for row in rows)
        path=Path(rows[0][4]); assert path.name.startswith('nanotb_retok_')
        recipe._cleanup_retok_dir(str(path),0)
        print('RESULT '+json.dumps(dict(wall=max(row[1] for row in rows),fit=rows[0][5],retok=rows[0][6],
                   tokens=rows[0][7],rank0_peak_kib=rows[0][8],product=[*rows[0][2],*rows[0][3]])),flush=True)


if __name__=='__main__':main()
