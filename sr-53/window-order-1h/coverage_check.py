import sys
from pathlib import Path
import numpy as np
sys.path.insert(0,sys.argv[1]); from train import build_eval_aligned_bins as bins
src=np.load(sys.argv[2]); lens=np.diff(src,axis=1).ravel(); h=np.random.default_rng(0).integers(0,2**31,len(src));
for T in [16384,32768]:
 S=T//2; warm=T//4
 def span(n,w):
    a=min(w*S,max(0,n-T));return a+(warm if w else 0),min(n,a+T)
 def union(arr):
    end=0; total=0
    for a,b in sorted(arr):total+=max(0,b-max(a,end));end=max(end,b)
    return total
 for nwin in range(2,39):
    n=T+S*(nwin-2)+1; off=np.array([[0,n]]);hv=h[:1]; exp=[span(n,(int(hv[0])+w)%nwin) for w in range(nwin)]; actual=[]
    for ep in range(nwin+1):
        (_,lo,hi,skip),=bins(off,T,sess_hashes=hv,epoch=ep)[0];actual.append((lo+skip,hi))
    assert sorted(actual[:-1])==sorted(exp) and actual[0]==actual[-1]==exp[0]
 for E in (2,3,4):
    totals=[0,0];
    for n,hv in zip(lens,h):
        n=int(n);count=1+(max(n-T,0)+S-1)//S; ev=(count+1)//2
        for j in range(2):
            seq=[]
            for k in range(E):
                u=k%count; delta=(2*u if u<ev else 2*(u-ev)+1) if j else u
                seq.append(span(n,(int(hv)+delta)%count))
            totals[j]+=union(seq)
    print(f'T={T} visits={E} adjacent={totals[0]} interleaved={totals[1]} gain={totals[1]/totals[0]-1:.3%}',flush=True)
