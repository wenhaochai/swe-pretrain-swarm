"""Fresh eight-process pre-CUDA rank group; fixed smoke-size train selection."""
import hashlib
import importlib.util
import json
import multiprocessing as mp
import os
from pathlib import Path
import statistics
import sys
import tempfile
import time
from types import SimpleNamespace

import numpy as np

here = Path(__file__).resolve().parent
sys.path[:0] = [str(here/'recipe'), '/task']
import train as alternative
from rank_source import open_rank_source


def digest(x):
    return hashlib.sha256(memoryview(np.ascontiguousarray(x)).cast('B')).hexdigest()


def rank_main(module, rank, args, gate, results, skip):
    gate.wait(120); t=time.perf_counter(); cpu=time.process_time()
    out=module.run_pre_cuda_fused_setup(args,rank,8,time.time())
    wall=time.perf_counter()-t; cpu=time.process_time()-cpu
    assert all((x is None)==(rank!=0 and skip) for x in out[1:4])
    # All ranks' returned arrays, not only rank zero's files.
    common=[digest(x) for x in out[6:12]]
    common.append(tuple(out[4].encode('ASCII Δ\n 42')))
    if rank==0:
        meta=out[13]; meta.close()
        common0=(out[12],hashlib.sha256((Path(args.out)/'custom_tok.json').read_bytes()).hexdigest())
    else: common0=None
    results.put((rank,wall,cpu,common,common0,len(out[6]),out[14]))


def block(module,skip):
    ctx=mp.get_context('fork'); gate=ctx.Barrier(8); q=ctx.Queue()
    with tempfile.TemporaryDirectory() as temp:
        args=SimpleNamespace(data='/data',out=temp,meta_timeout_s=110,dyn_eval=0,ptr_enable=0,ema_enable=0,
                             target_vocab=4096,tok_fit_docs=32,seed=5462,tok_fit_slice_toks=1024,
                             tok_fit_max_mb=4,tok_fit_tc_frac=.10,max_steps=8,seq_len=256,batch=2)
        ps=[ctx.Process(target=rank_main,args=(module,r,args,gate,q,skip)) for r in range(8)]
        for p in ps:p.start()
        try:
            rows=sorted(q.get(timeout=120) for _ in ps)
            for p in ps:p.join(30);assert p.exitcode==0
        finally:
            for p in ps:
                if p.is_alive():p.terminate();p.join()
        assert all(r[3]==rows[0][3] and r[5:]==rows[0][5:] for r in rows)
        full=rows[0][3:6]; workdir=Path(rows[0][-1]); assert workdir.name.startswith('nanotb_retok_')
        module._cleanup_retok_dir(str(workdir),0)
        return max(r[1] for r in rows),sum(r[2] for r in rows[1:]),full


def main(parent):
    os.sched_setaffinity(0,sorted(os.sched_getaffinity(0))[:6])
    spec=importlib.util.spec_from_file_location('parent_train',parent/'train.py')
    base=importlib.util.module_from_spec(spec);sys.modules[spec.name]=base;spec.loader.exec_module(base)
    # The enabled path must still build working source inputs on nonleaders.
    path='/data/tokenizer/tokenizer.json'
    toks,off,dec=open_rank_source(7,1,'/data/train',path,alternative.load_source_tokens,alternative.SourceDecoder)
    assert dec.decode_body(toks,*map(int,off[0])) == base.SourceDecoder(path).decode_body(toks,*map(int,off[0]))
    del toks,off,dec
    ref=None; times=[[],[]]; cpus=[[],[]]
    for k in range(4):
        for j in (k%2,1-k%2):
            wall,cpu,full=block((base,alternative)[j],j)
            if ref is None:ref=full
            assert full==ref; times[j].append(wall);cpus[j].append(cpu)
        print('pair',k,'wall',times[0][-1],times[1][-1],'nonleader cpu',cpus[0][-1],cpus[1][-1],flush=True)
    print('exact tokens',full[-1], 'median wall',list(map(statistics.median,times)),
          'median nonleader cpu',list(map(statistics.median,cpus)),flush=True)


if __name__=='__main__':main(Path(sys.argv[1]))
