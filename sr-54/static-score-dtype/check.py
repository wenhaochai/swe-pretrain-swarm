"""Actual CPU scorer on train crops, plus isolated long-window head+harness replay."""
import gzip
import importlib.util
import itertools
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import numpy as np
import torch
from torch.profiler import ProfilerActivity, profile

HERE=Path(__file__).resolve().parent
MODEL='sr-53/macro-static-trunk/recipe/model.py'
RECIPE=(HERE.parents[1]/MODEL).parent
sys.path.insert(0,str(RECIPE)); sys.path.append('/task')
from nanotb.bpb import causal_check, token_bits, stateless_probe_init, stateless_probe_check
spec=importlib.util.spec_from_file_location('head_checks',HERE.parent/'static-logit-output/check.py')
hc=importlib.util.module_from_spec(spec); spec.loader.exec_module(hc)


def paired(funcs):
    expected=funcs[0](); rows=[]
    for order in itertools.permutations(range(3)):
        row=[None]*3
        for j in order:
            wall,cpu=time.perf_counter_ns(),time.process_time_ns(); bits=funcs[j]()
            row[j]=[(time.perf_counter_ns()-wall)/1e6,(time.process_time_ns()-cpu)/1e6]
            assert np.isfinite(bits[1:]).all() and bits.tobytes()==expected.tobytes()
        rows.append(row)
    return rows


class HeadOnly:
    bos_id=None
    context=4097
    def __init__(self,fn,emb,w): self.fn,self.emb,self.w=fn,emb,w
    def logits(self,x): return self.fn(self.emb[x.reshape(-1)],self.w,*x.shape)


def main(run,tmp):
    torch.set_num_threads(1); torch.manual_seed(5451)
    mods=[]; heads=[]
    for j,ref in enumerate(('b16c18d1','11f7bddb',None)):
        path=RECIPE/'model.py'
        if ref:
            path=tmp/f'model{j}.py'; path.write_bytes(subprocess.check_output(['git','-C',str(HERE),'show',ref+':'+MODEL]))
        spec=importlib.util.spec_from_file_location(f'm{j}',path); mod=importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
        mods.append(mod.load(str(run/'static'),'cpu')); heads.append(hc.head_fn(path.read_text()))
    with gzip.open(run/'fixture/train/sessions.jsonl.gz','rt') as f: texts=[json.loads(next(f))['text'] for _ in range(3)]
    rows=[]
    for bf in (False,True):
        os.environ['NANOTB_CPU_BF16_TEST']=str(int(bf)); dtype=torch.bfloat16 if bf else torch.float32
        crops=[mods[0].tokenize(s)[:769] for s in texts]; assert all(len(c)==769 for c in crops)
        probes=[stateless_probe_init(m,crops[0],'cpu',max_window=512) for m in mods]
        for ids in crops:
            vals=[token_bits(m,ids,'cpu',max_window=512) for m in mods]; assert vals[0].tobytes()==vals[1].tobytes()==vals[2].tobytes() and np.isfinite(vals[0][1:]).all()
        guards=[(causal_check(m,crops[-1],'cpu',max_window=512),stateless_probe_check(m,p,'cpu')) for m,p in zip(mods,probes)]
        assert all(c['ok'] and c['checks'] and s['ok'] and not s['skipped'] for c,s in guards)
        for b,t in ((1,512),(8,512),(9,457)):
            x=torch.tensor((ids*(1+b*t//len(ids)))[:b*t]).reshape(b,t); outs=[m.logits(x) for m in mods]
            assert [o.dtype for o in outs]==[torch.float32,torch.float32,dtype]
            assert all(torch.equal(o.float().view(torch.uint8),outs[0].view(torch.uint8)) for o in outs)
        del outs
        # More than 4096 projection positions and more than one 2048-row judge normalization chunk.
        emb=torch.randn(1024,64).to(dtype); w=torch.randn(1024,64).to(dtype)
        fake=[HeadOnly(f,emb,w) for f in heads]; seq=torch.randint(1024,(6500,)).tolist()
        for kind,arms,ids,L in [('full',mods,crops[1],512),('head_only',fake,seq,4097)]:
            calls=[lambda m=m: token_bits(m,ids,'cpu',max_window=L) for m in arms]
            timing=paired(calls); alloc=[]
            for f in calls:
                with profile(activities=[ProfilerActivity.CPU],profile_memory=True) as p: f()
                alloc.append(sum(max(0,e.self_cpu_memory_usage) for e in p.events()))
            rows.append(dict(bf16=bf,kind=kind,ms=timing,cumulative_positive_cpu_bytes=alloc,guard_diffs=[(c['max_diff'],s['max_diff']) for c,s in guards]))
    print(json.dumps(rows),flush=True)


if __name__=='__main__':
    with tempfile.TemporaryDirectory() as t: main(Path(sys.argv[1]),Path(t))
