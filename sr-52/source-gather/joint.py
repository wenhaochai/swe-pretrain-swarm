"""Cross source/target buffer patches on the real single-rank shard writer."""
import argparse
from contextlib import contextmanager
import hashlib
import importlib.util
import os
from pathlib import Path
import sys
import tempfile
from time import perf_counter
from types import SimpleNamespace
from unittest.mock import patch

os.sched_setaffinity(0, sorted(os.sched_getaffinity(0))[:2])
os.environ['TOKENIZERS_PARALLELISM']='false'
import numpy as np
here=Path(__file__).resolve().parent
recipe=here.parents[0]/'attempt-novelty/recipe'
sys.path.insert(0,str(recipe))
import train


def module(folder, mode):
    target=folder/mode
    spec=importlib.util.spec_from_file_location('worker_'+mode,target/'train.py');mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod);return mod


def measure(mod,dec,tok,tokens,offs,temp):
    times=[]
    @contextmanager
    def timed_write(path,*args,**kwargs):
        start=perf_counter()
        with open(path,*args,**kwargs) as f: yield f
        times.append(perf_counter()-start)
    def opener(path,*args,**kwargs):
        if Path(path).name=='shard_0.u16' and args==('wb',):return timed_write(path,*args,**kwargs)
        return open(path,*args,**kwargs)
    with tempfile.TemporaryDirectory(dir=temp) as scratch, patch.object(mod,'open',opener,create=True), patch.object(mod,'_pick_retok_dir',lambda *_:scratch):
        args=SimpleNamespace(max_steps=1,seq_len=256,batch=1,out=scratch)
        ids,bounds,indices,_,stats=mod.retokenize_corpus_parallel(tokens,offs,dec,tok,args,0,1,False)
        assert stats['threads_per_rank']==2 and np.array_equal(indices,np.arange(len(offs))) and len(times)==1
        return times[0],(hashlib.sha256(ids).hexdigest(),bounds.tobytes(),len(ids))


def run(root,workers):
    with tempfile.TemporaryDirectory() as td:
        temp=Path(td); modes=['A','S','T','ST']; mods={m:module(workers,m) for m in modes}
        decs={m:mods[m].SourceDecoder(root/'tokenizer/tokenizer.json') for m in modes}
        t,off=train.load_source_tokens(root/'train');rng=np.random.default_rng(5221);sel=rng.choice(len(off),384,replace=False)
        tok=train.fit_copy_tokenizer(t,off[sel[:256]],decs['A'],32768,256,5221,slice_toks=4096,max_mb=16)
        print('vocab',tok.vocab_size,'cpus',os.sched_getaffinity(0),flush=True)
        for sample in (sel[256:320],sel[320:]):
            offs=off[sample];print('source IDs',int(np.diff(offs,axis=1).sum()),flush=True)
            def trial(m):return measure(mods[m],decs[m],tok,t,offs,temp)
            _,ref=trial('A');assert all(trial(m)[1]==ref for m in modes[1:]);print('packed ids',ref[2],flush=True)
            ratios=[]
            for perm in [(0,1,3,2),(1,2,0,3),(2,3,1,0),(3,0,2,1)]:
                times={}
                for i in perm:
                    m=modes[i];times[m],sig=trial(m);assert sig==ref
                ratios.append([times['S']/times['A'],times['T']/times['A'],times['ST']/times['A'],times['ST']/times['T']]);print('seconds',times,flush=True)
            print('paired median S/A,T/A,ST/A,ST/T',np.median(ratios,axis=0),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('workers',type=Path);run(**vars(p.parse_args()))
