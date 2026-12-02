"""Static model output bytes and CPU allocation events across the head chunk boundary."""
import ast
import gzip
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import numpy as np
import torch
from torch.profiler import profile, ProfilerActivity

HERE = Path(__file__).resolve().parent
MODEL = 'sr-53/macro-static-trunk/recipe/model.py'
recipe = (HERE.parents[1]/MODEL).parent
sys.path.insert(0, str(recipe)); sys.path.append('/task')
from nanotb.bpb import causal_check, stateless_probe_init, stateless_probe_check, token_bits


def head_fn(source):
    cls = next(n for n in ast.parse(source).body if getattr(n, 'name', '') == '_M')
    fn = next(n for n in cls.body if getattr(n, 'name', '') == 'logits')
    start = next(i for i,n in enumerate(fn.body) if isinstance(n,ast.Assign) and getattr(n.targets[0],'id','') == 'W')
    tail = ast.unparse(ast.Module(body=fn.body[start+1:],type_ignores=[])).replace('self.device','h.device')
    ns = dict(torch=torch); exec('def head(h,W,B,T):\n'+'\n'.join('    '+l for l in tail.splitlines()),ns); return ns['head']


def times(funcs):
    for f in funcs: f()
    rows=[]
    for k in range(6):
        row=[None,None]
        for j in (k%2,1-k%2):
            wall,cpu=time.perf_counter_ns(),time.process_time_ns(); funcs[j]()
            row[j]=[(time.perf_counter_ns()-wall)/1e6,(time.process_time_ns()-cpu)/1e6]
        rows.append(row)
    return rows


def equal(a,b):
    assert a.dtype==b.dtype==torch.float32 and a.shape==b.shape and a.stride()==b.stride()
    assert torch.equal(a.view(torch.uint8),b.view(torch.uint8))


def test(run,base):
    torch.set_num_threads(1); torch.manual_seed(5492)
    src=[base.read_text(),(recipe/'model.py').read_text()]; funcs=[head_fn(s) for s in src]
    heads=[]
    for dtype in (torch.float32,torch.bfloat16):
        w=torch.randn(1024,64).to(dtype)
        for n in (1,4095,4096,4097,8193):
            h=torch.randn(n,64).to(dtype); calls=[lambda f=f:f(h,w,1,n) for f in funcs]; equal(*(f() for f in calls))
            mem=[]
            for f in calls:
                with profile(activities=[ProfilerActivity.CPU],profile_memory=True) as p: result=f()
                mem.append(sum(max(0,e.self_cpu_memory_usage) for e in p.events())); del result
            heads.append(dict(dtype=str(dtype),n=n,positive_alloc_bytes=mem))
    wraps=[]
    for i,path in enumerate([base,recipe/'model.py']):
        spec=importlib.util.spec_from_file_location('arm_model'+str(i),path); m=importlib.util.module_from_spec(spec); spec.loader.exec_module(m); wraps.append(m.load(str(run/'static'),'cpu'))
    with gzip.open(run/'fixture/train/sessions.jsonl.gz','rt') as f: texts=[json.loads(next(f))['text'] for _ in range(3)]
    crops=[wraps[0].tokenize(s)[:289] for s in texts]; assert all(len(c)==289 for c in crops)
    fw=[]
    for bf in ('0','1'):
        os.environ['NANOTB_CPU_BF16_TEST']=bf
        probes=[stateless_probe_init(w,crops[0],'cpu',max_window=128) for w in wraps]
        for c in crops:
            bits=[np.asarray(token_bits(w,c,'cpu',max_window=128)) for w in wraps]; assert bits[0].tobytes()==bits[1].tobytes() and np.isfinite(bits[0][1:]).all()
        assert all(causal_check(w,crops[-1],'cpu',max_window=128)['ok'] for w in wraps)
        sts=[stateless_probe_check(w,p,'cpu') for w,p in zip(wraps,probes)]; assert all(s['ok'] and not s['skipped'] for s in sts)
        for b,t in ((1,289),(8,512),(9,457)):
            x=torch.tensor((crops[0]*((b*t)//289+1))[:b*t]).reshape(b,t); calls=[lambda w=w:w.logits(x) for w in wraps]; equal(*(f() for f in calls))
            fw.append(dict(bf16=bf=='1',shape=[b,t],ms=times(calls)))
    print(json.dumps(dict(heads=heads,full=fw)),flush=True)


if __name__=='__main__':
    with tempfile.TemporaryDirectory() as tmp:
        base=Path(tmp)/'model.py'; base.write_bytes(subprocess.check_output(['git','-C',str(HERE),'show','b16c18d1:'+MODEL])); test(Path(sys.argv[1]),base)
