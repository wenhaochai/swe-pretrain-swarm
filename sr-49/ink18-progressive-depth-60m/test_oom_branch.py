"""Executes the real _run_main Python control flow with CPU-only preflight doubles.

python -IB test_oom_branch.py recipe/train.py [--expect-shadow]
Stops before any data, torch imports, model construction or training. This does not
simulate allocator pressure, CUDA kernels, or simultaneous multi-rank execution.
"""
import argparse
import ast
from contextlib import redirect_stderr, redirect_stdout
import io
from pathlib import Path
from types import SimpleNamespace as NS
import traceback


class OOM(RuntimeError): pass
class AfterPreflight(Exception): pass


def run(source, failures, peer_failures, shadow):
    tree = ast.parse(source)
    tree.body = [next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == '_run_main')]
    args = NS(seed=0,max_steps=0,seq_len=32768,batch=8,prog_3stage=True,stage3_double_batch=1,
              stage1_end=.2,stage2_end=.7,smem_ce=True,compile=False,preflight=True,split_checkpoint_loop=1,data='unused')
    probes, reductions = [], []
    def probe(a,n,*unused):
        probes.append((n,a.split_checkpoint_loop))
        if len(probes) in failures: raise OOM('synthetic rank-local OOM')
        return 50.,55.
    def reduce(t,op):
        reductions.append(t[0].val)
        if len(reductions) in peer_failures: t[0].val=1
    class Scalar:
        def __init__(self,v): self.val=v
        def item(self): return self.val
    class Tensor(list):
        def item(self):
            assert len(self)==1
            return self[0].item()
    def finish(*unused): raise AfterPreflight
    noop=lambda *a,**kw: None
    dist=NS(init_process_group=noop,get_rank=lambda:0,get_world_size=lambda:8,all_reduce=reduce,ReduceOp=NS(MAX=1),is_initialized=lambda:True,destroy_process_group=noop,barrier=noop)
    cuda=NS(OutOfMemoryError=OOM,is_available=lambda:True,set_device=noop,empty_cache=noop)
    torch=NS(device=lambda *a:NS(type='cuda'),manual_seed=noop,backends=NS(cuda=NS(matmul=NS()),cudnn=NS()),cuda=cuda,float32=0,int32=1,tensor=lambda v,**kw:Tensor(Scalar(i) for i in v))
    g=dict(_PROCESS_START=0,parse=lambda:args,os=NS(environ={'WORLD_SIZE':'8'},path=NS(join=finish)),torch=torch,dist=dist,timedelta=noop,traceback=traceback,run_peak_gpu_preflight=probe,_cleanup_retok_dir=noop)
    exec(compile(tree,'train.py','exec'),g)
    with redirect_stderr(io.StringIO()), redirect_stdout(io.StringIO()):
        try: g['_run_main']()
        except UnboundLocalError as e:
            assert shadow and failures and 'traceback' in str(e), str(e)
            return 'shadow',probes,reductions
        except AfterPreflight: return 'ready',probes,reductions
    raise AssertionError('unexpected return')


def main():
    p=argparse.ArgumentParser(); p.add_argument('trainer',type=Path); p.add_argument('--expect-shadow',action='store_true'); a=p.parse_args()
    source=a.trainer.read_text(); double=(65536,1); full=(65536,0); small=(32768,0)
    for local,remote,expected,flags in [([],[],[double],[0]),([1],[],[double,full],[1,0]),([],[1],[double,full],[0,0]),([1,2],[],[double,full,small],[1,1]),([],[1,2],[double,full,small],[0,0])]:
        result=run(source,local,remote,a.expect_shadow)
        want=('shadow',[double],[]) if local and a.expect_shadow else ('ready',expected,flags)
        assert result==want,(local,remote,result,want)
    print('PASS: five mocked probe sequences; local shadow expected =',a.expect_shadow)


if __name__=='__main__': main()
