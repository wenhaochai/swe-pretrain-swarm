"""Compare both real preflight reports (two Gloo ranks, synthetic gradients)."""
import inspect
import json
import os
from pathlib import Path
import sys
import tempfile
from unittest.mock import patch

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE),str(HERE.parent/'d-packed-mlp-abba'/'job')]
from check import extrema
import train


def worker(rank,root):
    os.sched_setaffinity(0,{rank})
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    dist.init_process_group('gloo',init_method='file://'+str(root/'rdzv'),rank=rank,world_size=2)
    old='not torch.equal(actual, expected[name]) or not torch.isfinite(actual).all().item()'
    src=inspect.getsource(train.preflight)
    assert src.count(old)==1
    ns={}
    exec(src.replace(old,'not extrema(actual, expected[name])'),dict(vars(train),extrema=extrema),ns)
    results=[]
    try:
        for case in ('finite','different','matching_inf','candidate_nan'):
            reports=[]
            for gate in (train.preflight,ns['preflight']):
                m=torch.nn.Linear(3,5)
                A,B=object(),object()
                def fb():
                    for p in m.parameters(): p.grad=torch.ones_like(p)
                    if rank==1:
                        if case=='matching_inf': m.weight.grad[-1,0]=float('inf')
                        elif train.M._MLP_POST is B and case=='candidate_nan': m.weight.grad[-1,0]=float('nan')
                        elif train.M._MLP_POST is B and case=='different': m.weight.grad[-1,0]=2
                    return torch.tensor(1.)
                # The generated candidate has its own globals dictionary.
                with patch.dict(gate.__globals__,{'packed_stage':lambda stock,compile_:B}):
                    reports.append(gate(m,{'A':A},False,fb))
            stock,candidate=reports
            assert stock==candidate and stock['passed']==(case=='finite'),(case,stock,candidate)
            assert stock['by_rank'][0]['bad_gradients']==[]
            if case!='finite':
                assert stock['by_rank'][1]['bad_gradients']==['weight']
                assert stock['stock_replay']['passed']==(case!='matching_inf')
            results.append(dict(case=case,report=stock))
        if rank==0:
            with (root/'reports.json').open('x') as f: json.dump(results,f,indent=1)
    except BaseException:
        import traceback
        traceback.print_exc()
        raise
    finally:
        dist.destroy_process_group()


if __name__=='__main__':
    if not __debug__: raise RuntimeError('assertions required')
    if len(sys.argv)==4 and sys.argv[1]=='worker':
        worker(int(sys.argv[2]),Path(sys.argv[3]))
    else:
        import subprocess
        with tempfile.TemporaryDirectory() as td:
            root=Path(td)
            procs=[subprocess.Popen([sys.executable,'-IB',__file__,'worker',str(rank),td]) for rank in range(2)]
            codes=[p.wait(timeout=180) for p in procs]
            assert codes==[0,0],codes
            with Path(sys.argv[1]).open('xb') as f: f.write((root/'reports.json').read_bytes())
            print('Matched both distributed reports on four cases.',flush=True)
