"""Fixed nested key; check 63 periodicities and all contiguous prefix cuts."""
import ast,hashlib,json,sys
from pathlib import Path
import numpy as np
root=Path(__file__).resolve().parent.parent
src=(root/'data-v2-retok-bitreverse/bench.py').read_bytes();assert hashlib.sha256(src).hexdigest()=='725585a67ec0b91abb819305f455a1364020c7c71bbd4bca0ee841c862603577';fn,=[x for x in ast.parse(src).body if isinstance(x,ast.FunctionDef) and x.name=='reverse'];exec(compile(ast.Module(body=[fn],type_ignores=[]),'previous-reverse','exec'))
ref=(root/'data-v2-retok-bitreverse/checked.json').read_bytes();assert hashlib.sha256(ref).hexdigest()=='8bb09c93d1744dd6df1b4c9ac09c07256533a354592b2d4c7fe7a56bd3330e8b';prior=json.loads(ref)['rows'];off=np.load('/data/train/offsets.npy',allow_pickle=False);n=len(off);length=off[:,1].astype(np.int64)-off[:,0];ix=np.arange(n);cuts=np.arange(n+1);mult=0x9e3779b97f4a7c15

def golden(n):
    if n<2:return np.arange(n)
    inner=np.arange(1,n-1);keys=inner.astype(np.uint64)*np.uint64(mult);return np.r_[0,n-1,inner[np.argsort(keys)]]
for s in range(130):assert golden(s).tolist()==(list(range(s)) if s<2 else [0,s-1]+sorted(range(1,s-1),key=lambda i:(i*mult)%2**64))
g=golden(n);b=np.array(reverse(n));assert np.array_equal(np.sort(g),ix);prev=ix[:0];rows=[]
for row in prior:
    k=row['docs'];new=np.sort(g[:k]);assert np.isin(prev,new).all();prev=new
    for arm,idx in [('native',np.linspace(0,n-1,k,dtype=np.int64)),('bitreverse',np.sort(b[:k])),('golden',new)]:
        discrepancy=float(np.abs(n*np.searchsorted(idx,cuts)-k*cuts).max()/n);gap=int(np.diff(idx).max());w=length[idx];loads=np.add.reduceat(w,np.linspace(0,k,9,dtype=np.int64)[:-1]);imb=float(loads.max()/loads.mean())
        if arm!='golden':assert (discrepancy,gap,imb)==tuple(row[arm][v] for v in ('max_prefix_count_error','max_gap','rank_max_over_mean'))
        tv=[float(.5*np.abs(np.bincount(idx%m,minlength=m)/k-np.bincount(ix%m,minlength=m)/n).sum()) for m in range(2,65)];item=dict(k=k,arm=arm,max_prefix_error=discrepancy,max_gap=gap,rank_max_over_mean=imb,max_tv=max(tv),worst_modulus=2+int(np.argmax(tv)),parity_tv=tv[0]);rows.append(item);print(item,flush=True)
with Path(sys.argv[1]).open('x') as f:json.dump(dict(rows=rows),f,indent=2);f.write('\n')
