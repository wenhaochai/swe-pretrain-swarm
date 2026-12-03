"""Compare metadata preparation into StageLoader host slots, after bin assembly."""
import argparse
import ast
import json
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import numpy as np


def fill(ids, cats, eligible, eos, slots):
    out,cu,tgt,cat,valid=slots
    np.copyto(out,ids)
    # Preserve row-local roll even on the masked final target.
    tgt[:,:-1]=ids[:,1:];tgt[:,-1]=ids[:,0]
    cat[:,:-1]=cats[:,1:];cat[:,-1]=cats[:,0]
    is_eos=ids==eos
    valid[:,:-1]=eligible[:,1:] & ~is_eos[:,:-1] & ~is_eos[:,1:]
    valid[:,-1]=False
    starts=np.empty(ids.shape,dtype=bool);starts[:,0]=True;starts[:,1:]=is_eos[:,:-1]
    indices=np.flatnonzero(starts);n=len(indices)+1
    cu[:n-1]=indices;cu[n-1]=ids.size
    return n,int(np.diff(cu[:n]).max())


def original(root):
    env={'np':np,'EOS_ID':-1}
    for file,name in [('train.py','build_dense_targets'),('model.py','doc_boundaries_and_pos_np')]:
        source=(root/file).read_bytes();tree=ast.parse(source)
        tree.body=[f for f in tree.body if isinstance(f,ast.FunctionDef) and f.name==name];assert len(tree.body)==1
        exec(compile(tree,file,'exec'),env)
    def ref(ids,cats,elig,eos,slots):
        out,cu,ot,oc,ov=slots;t,c,v=env['build_dense_targets'](ids,cats,elig,eos)
        cuts,mx,_,_=env['doc_boundaries_and_pos_np'](ids,eos)
        out[:]=ids;ot.reshape(-1)[:]=t;oc.reshape(-1)[:]=c;ov.reshape(-1)[:]=v;cu[:len(cuts)]=cuts
        return len(cuts),mx
    return ref


def buffers(b,t):
    return (np.empty((b,t),dtype=np.int64),np.empty(b*t+1,dtype=np.int32),np.empty((b,t),dtype=np.int64),
            np.empty((b,t),dtype=np.uint8),np.empty((b,t),dtype=bool))


def main(root):
    ref=original(root);rng=np.random.default_rng(53);eos=31
    for b,t in ((2,1),(2,7),(2,16384),(1,32768),(2,32768)):
        a,z=buffers(b,t),buffers(b,t)
        for pattern in ('none','all','mixed'):
            ids=rng.integers(eos,size=(b,t),dtype=np.int64);cats=rng.integers(7,size=(b,t),dtype=np.uint8);elig=rng.random((b,t))<.8
            if pattern=='all':ids.fill(eos)
            if pattern=='mixed':ids[:,::193]=eos;ids[:,-2:]=eos
            args=ids,cats,elig,eos
            (n,mx)=ref(*args,a);assert fill(*args,z)==(n,mx)
            for i,(v,w) in enumerate(zip(a,z,strict=True)):
                assert np.array_equal(v[:n] if i==1 else v,w[:n] if i==1 else w)
            if t>=16384 and pattern=='mixed':
                ms=[[],[]]
                for k in range(80):
                    for i in ((0,1) if k%2==0 else (1,0)):
                        start=perf_counter_ns();(ref,fill)[i](*args,(a,z)[i]);ms[i].append((perf_counter_ns()-start)/1e6)
                print(json.dumps(dict(B_local=b,T=t,median_ms=list(map(median,ms)),exact=True)),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('job',type=Path);main(p.parse_args().job)
