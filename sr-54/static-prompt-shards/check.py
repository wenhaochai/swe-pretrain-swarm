"""Paired CPU assignment trials, with complete schedule equality checked outside timing."""
import ast
import collections
import heapq
import json
from pathlib import Path
import subprocess
import time

import numpy as np

HERE=Path(__file__).resolve().parent
TRAIN='sr-53/macro-static-trunk/recipe/train.py'
NAME='assign_shards_from_prompt_hashes'
NAMES={NAME,'GoldenEpochResampler','build_eval_aligned_bins','compute_bin_costs','pack_epoch_sharded_bins','build_serpentine_workmatched_perm'}


def load(text):
    tree=ast.parse(text); tree.body=[n for n in tree.body if getattr(n,'name','') in NAMES]
    ns=dict(np=np,collections=collections,heapq=heapq); exec(compile(tree,TRAIN,'exec'),ns); return ns


def equal(a,b):
    assert a[1:]==b[1:] and a[0].dtype==b[0].dtype==np.int32 and a[0].shape==b[0].shape and a[0].tobytes()==b[0].tobytes()


def main():
    base=load(subprocess.check_output(['git','-C',str(HERE),'show','b16c18d1:'+TRAIN],text=True))
    alt=load((HERE.parents[1]/TRAIN).read_text()); funcs=(base[NAME],alt[NAME]); rng=np.random.default_rng(5472)
    tests=0
    for n in (0,1,63,64,65,127,128,513):
        orig=rng.bit_generator.random_raw(2*n); keys=orig[::2]; keys[::5]=np.uint64(2**64-1); keys[1::3]=0
        for key in (keys,keys.view(np.int64),keys[::-1],np.zeros_like(keys)):
            for shards in (0,1,2,16,32):
                for seed in (0,1,1337):
                    equal(*(f(key,shards,seed) for f in funcs)); tests+=1
    offs=np.load('/data/train/offsets.npy',mmap_mode='r'); n=len(offs); unique=rng.permutation(n).astype(np.uint64)+(np.uint64(1)<<np.uint64(63)); mixed=unique.copy(); mixed[::7]=mixed[1]; mixed[2::19]=mixed[2::19]%np.uint64(16)
    hashes=rng.bit_generator.random_raw(n)
    for label,key in [('unique',unique),('mixed',mixed),('many-small-groups',rng.integers(0,n//3,size=n,dtype=np.uint64)),('one-group',np.zeros(n,dtype=np.uint64))]:
        rows=[]
        for k in range(6):
            out=[None,None]; times=[None,None]
            for j in (k%2,1-k%2):
                wall=time.perf_counter(); cpu=time.process_time(); out[j]=funcs[j](key,16,546+k)
                times[j]=[time.perf_counter()-wall,time.process_time()-cpu]
            equal(*out); rows.append(times)
        for t in (16384,32768):
            products=[]
            for ns,(sh,_,eff) in zip((base,alt),out):
                bins,bounds,cost=ns['pack_epoch_sharded_bins'](offs,t,sh,eff,None,hashes,True,128,5,[2048,-1]*6)
                perm=ns['build_serpentine_workmatched_perm'](bounds,cost,16,2,64,546,5)
                products.append((bins,bounds,cost.tobytes(),perm.tobytes()))
            assert products[0]==products[1]; del products
        print(json.dumps(dict(label=label,docs=n,prompts=out[0][1],edge_cases=tests,seconds=rows)),flush=True)


if __name__=='__main__': main()
