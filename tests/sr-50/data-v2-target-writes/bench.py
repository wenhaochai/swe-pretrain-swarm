"""Isolated stage-loader target writes only. Synthetic parity and timings; no GPU or corpus."""
import hashlib,itertools,json,os,sys,time
from pathlib import Path
os.environ['CUDA_VISIBLE_DEVICES']=''
import numpy as np
import torch
runtime,out=map(Path,sys.argv[1:]);assert hashlib.sha256((runtime/'train.py').read_bytes()).hexdigest()=='a6626f2d1b230f49934ea50c7da4825ca9371f8e0ea75699ac307c10e70d77f6'
sys.path.insert(0,str(runtime));import train as tr
EOS=17

def native(x,c,e,s):
    y,k,v=tr.build_dense_targets(x,c,e,EOS)
    for dst,src in zip(s,(y,k,v)):dst.numpy()[:]=src

def direct(x,c,e,s):
    y,k,v=(a.numpy().reshape(x.shape) for a in s)
    y[:,:-1]=x[:,1:];y[:,-1]=x[:,0];k[:,:-1]=c[:,1:];k[:,-1]=c[:,0]
    np.not_equal(x,EOS,out=v);v &= y!=EOS;v[:,:-1] &= e[:,1:];v[:,-1]=False

def slot(n):return tuple(torch.empty(n,dtype=d) for d in (torch.long,torch.uint8,torch.bool))
def verify(x,c,e,s):
    oracle=tr.build_dense_targets(x,c,e,EOS)
    for fn in (native,direct):
        fn(x,c,e,s)
        assert all(a.numpy().dtype==b.dtype and np.array_equal(a.numpy(),b) for a,b in zip(s,oracle))

cases=0
for T in range(1,6):
    s=slot(T);c=np.arange(T,dtype=np.uint8)[None,:]
    for bits in itertools.product((False,True),repeat=2*T):
        x=np.where(bits[:T],EOS,8).astype(np.int64)[None,:];e=np.array(bits[T:],dtype=bool)[None,:];verify(x,c,e,s);cases+=1
rng=np.random.default_rng(712);result={}
for B,T in [(2,16384),(1,32768)]:
    panel=[];ring=[slot(B*T) for _ in range(4)]
    for i in range(32):
        x=rng.integers(0,32768,(B,T),dtype=np.int64);c=rng.integers(0,9,(B,T),dtype=np.uint8);e=rng.random((B,T))>.01
        for row in range(B):
            x[row,i::2048]=EOS;e[row,:i*32]=False;e[row,T-1-i*16:]=False
        verify(x,c,e,ring[i%4]);panel.append((x,c,e))
    runs=[];iters=256
    for rev in (False,True):
        seq=panel[::-1] if rev else panel
        for fn in (native,direct,direct,native):
            t=time.process_time_ns();w=time.monotonic_ns()
            for i in range(iters):fn(*seq[i%len(seq)],ring[i%4])
            cpu=(time.process_time_ns()-t)/iters/1000;wall=(time.monotonic_ns()-w)/iters/1000;runs.append(dict(arm=fn.__name__,reverse=rev,cpu_us=cpu,wall_us=wall))
    result[f'{B}x{T}']=runs
with out.open('x') as f:json.dump(dict(exhaustive_cases=cases,stage_cases=64,iterations_per_timing=iters,host_memory='pageable CPU torch tensors',timings=result),f,indent=2);f.write('\n')
