"""Paired static epoch construction on full train source lengths, synthetic sampling."""
import ast
import collections
import heapq
import json
from pathlib import Path
import subprocess
import time
from types import SimpleNamespace

import numpy as np

HERE = Path(__file__).resolve().parent
TRAIN = 'sr-53/macro-static-trunk/recipe/train.py'
NAMES = {'GoldenEpochResampler','compute_bin_costs','build_eval_aligned_bins',
         'pack_epoch_sharded_bins','build_serpentine_workmatched_perm'}


def load(text):
    tree = ast.parse(text)
    tree.body = [n for n in tree.body if getattr(n,'name','') in NAMES]
    ns = dict(np=np, collections=collections, heapq=heapq)
    exec(compile(tree,TRAIN,'exec'),ns)
    return SimpleNamespace(**{n:ns[n] for n in NAMES})


def timed(fn):
    wall,cpu = time.perf_counter_ns(),time.process_time_ns()
    result = fn()
    return result,[(time.perf_counter_ns()-wall)/1e6,(time.process_time_ns()-cpu)/1e6]


def main():
    base=load(subprocess.check_output(['git','-C',str(HERE),'show','b16c18d1:'+TRAIN],text=True))
    alt=load((HERE.parents[1]/TRAIN).read_text()); mods=(base,alt)
    for T in (1,2047,2048,2049,16384):
        bins=[[],[(0,3,3+T,1)],[(1,5,T+4,0)],[(0,3,3+T,0),(1,T,T,0)],[(1,2,2+T//2,0),(0,7,7+T-T//2,0)]]
        for layers in (None,[-1],[0],[3,51,-1,T],[T+5]*3):
            a,b=[m.compute_bin_costs(bins,T,layers) for m in mods]; assert a.dtype==b.dtype==np.float64 and a.tobytes()==b.tobytes()
    offs=np.load('/data/train/offsets.npy',allow_pickle=False); n=len(offs); rng=np.random.default_rng(5463)
    hashes=rng.bit_generator.random_raw(n); shards=rng.integers(0,16,n)
    sampler=base.GoldenEpochResampler(rng.uniform(.6,1.,n),rng.integers(0,500,n),set(),5463)
    layers=[2048,-1]*6
    for T in (16384,32768):
        rows=[]
        for k in range(8):
            outputs=[None,None]; plan=[None,None]; component=[None,None]
            for j in (k%2,1-k%2):
                m=mods[j]
                def build():
                    bins,bounds,cost=m.pack_epoch_sharded_bins(offs,T,shards,16,sampler,hashes,True,128,k,layers)
                    perm=m.build_serpentine_workmatched_perm(bounds,cost,16,2,64,5463,k)
                    return bins,bounds,cost,perm
                outputs[j],plan[j]=timed(build)
            (bins,bounds,ca,pa),(other,ob,cb,pb)=outputs
            assert bins==other and bounds==ob and ca.tobytes()==cb.tobytes() and pa.tobytes()==pb.tobytes()
            for j in (1-k%2,k%2):
                a,component[j]=timed(lambda:mods[j].compute_bin_costs(bins,T,layers)); assert a.tobytes()==ca.tobytes()
            rows.append(dict(plan_ms=plan,cost_ms=component,n=len(bins),full=sum(len(s)==1 and s[0][2]-s[0][1]==T for s in bins)))
        print(json.dumps(dict(t=T,docs=n,rows=rows)),flush=True)


if __name__=='__main__': main()
