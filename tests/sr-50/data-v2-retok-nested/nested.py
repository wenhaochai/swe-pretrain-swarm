"""Check nesting vs coarse source-order representation on primary train offsets only."""
import hashlib,heapq,json,sys
from pathlib import Path
import numpy as np

def traversal(n):
    if n<2:return list(range(n))
    order=[0,n-1];q=[(1-n,0,n-1)]
    while q:
        _,a,b=heapq.heappop(q)
        if b-a<=1:continue
        mid=(a+b)//2;order.append(mid)
        for l,r in ((a,mid),(mid,b)):
            if r-l>1:heapq.heappush(q,(l-r,l,r))
    return order

for size in range(100):assert sorted(traversal(size))==list(range(size))
p=Path(__file__).resolve().parent.parent/'data-v2-retok-calibration/checked.json';assert hashlib.sha256(p.read_bytes()).hexdigest()=='ae25154ca564ca02af4e92bb53cfad9e31da76a54bf98d0f17102b66ac7f322c';base=json.loads(p.read_text())
off=np.load('/data/train/offsets.npy',allow_pickle=False);n=len(off);assert n==base['source_docs'];lens=off[:,1].astype(np.int64)-off[:,0];order=np.array(traversal(n));assert np.array_equal(np.sort(order),np.arange(n));kset={v['projected_docs']-d for v in base['measured'] for d in (0,1)};bins=np.linspace(0,n,65,dtype=np.int64);rows=[];prev=np.array([],np.int64)
for k in sorted(kset):
    nat=np.linspace(0,n-1,k,dtype=np.int64) if k<n else np.arange(n);nested=np.sort(order[:k]);assert np.isin(prev,nested).all();prev=nested
    row=dict(docs=k)
    for arm,idx in [('native',nat),('nested',nested)]:
        assert idx[0]==0 and idx[-1]==n-1 and np.all(idx[1:]>idx[:-1]);w=lens[idx];bounds=np.linspace(0,k,9,dtype=np.int64);loads=np.add.reduceat(w,bounds[:-1]);expected=np.diff(bins)*k/n;obs=np.diff(np.searchsorted(idx,bins));assert obs.sum()==k and loads.sum()==w.sum()
        row[arm]=dict(max_gap=int(np.diff(idx).max()),max_bin_relative_error=float(np.max(abs(obs/expected-1))),source_tokens=int(w.sum()),rank_max_over_mean=float(loads.max()/loads.mean()))
    rows.append(row);print(row)
with Path(sys.argv[1]).open('x') as f:json.dump(dict(nesting_verified=True,rows=rows),f,indent=2);f.write('\n')
