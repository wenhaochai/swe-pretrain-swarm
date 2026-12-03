"""Endpoint-first bit reversal on the same source offsets, counts, metrics as midpoint."""
import hashlib,json,sys,heapq
from pathlib import Path
import numpy as np

base=Path(__file__).resolve().parent.parent/'data-v2-retok-nested';p=base/'nested.py';ref=base/'checked.json';assert hashlib.sha256(p.read_bytes()).hexdigest()=='afdb143d7c4b1812b8fe4f6a3f0029fa1f311a73513438dcebda9af3d6365570' and hashlib.sha256(ref.read_bytes()).hexdigest()=='72dad396656200417ed517f9a9cdd77722c04c5792dff619755fc4f9d4d793d0';previous=json.loads(ref.read_text())['rows']
exec(p.read_text().split('for size in range(100):')[0])
def reverse(n):
    if n<2:return list(range(n))
    bits=(n-1).bit_length();order=[0,n-1]
    for i in range(1<<bits):
        j=int(format(i,f'0{bits}b')[::-1],2)
        if 0<j<n-1:order.append(j)
    return order
for n in range(130):assert sorted(reverse(n))==list(range(n))
off=np.load('/data/train/offsets.npy',allow_pickle=False);n=len(off);lens=off[:,1].astype(np.int64)-off[:,0];rev=np.array(reverse(n));assert np.array_equal(np.sort(rev),np.arange(n));mid=np.array(traversal(n));bins=np.linspace(0,n,65,dtype=np.int64);cuts=np.arange(n+1,dtype=np.int64);prev=np.array([],np.int64);rows=[]
for old in previous:
    k=old['docs'];br=np.sort(rev[:k]);assert np.isin(prev,br).all();prev=br;row=dict(docs=k)
    for arm,idx in [('native',np.linspace(0,n-1,k,dtype=np.int64)),('nested',np.sort(mid[:k])),('bitreverse',br)]:
        w=lens[idx];loads=np.add.reduceat(w,np.linspace(0,k,9,dtype=np.int64)[:-1]);obs=np.diff(np.searchsorted(idx,bins));expected=np.diff(bins)*k/n
        metrics=dict(max_gap=int(np.diff(idx).max()),max_bin_relative_error=float(np.max(abs(obs/expected-1))),source_tokens=int(w.sum()),rank_max_over_mean=float(loads.max()/loads.mean()))
        if arm!='bitreverse':assert metrics==old[arm]
        metrics['max_prefix_count_error']=float(np.max(np.abs(n*np.searchsorted(idx,cuts)-cuts*k))/n);row[arm]=metrics
    rows.append(row);print(k,[(arm,row[arm]['max_prefix_count_error']) for arm in ('native','nested','bitreverse')],row['bitreverse'],flush=True)
with Path(sys.argv[1]).open('x') as f:json.dump(dict(nesting_verified=True,prior_metrics_reproduced=True,rows=rows),f,indent=2);f.write('\n')
