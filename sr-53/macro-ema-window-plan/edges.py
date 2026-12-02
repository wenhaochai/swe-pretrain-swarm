"""Check global target ownership and full left context, independent of rank order."""
from collections import Counter
from pathlib import Path
import sys

import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'macro-static-trunk/recipe'))
from trunk_eval import window_plan

rng=np.random.default_rng(5309);cases=0
for T in (2,3,127,128,129,255,256,257,512):
    sizes=(0,1,T-1,T,T+1,3*T+7)
    for eos in (False,True):
        offs=[];ts=[];end=0
        for n in sizes:
            ts.extend([1]*n+[2]*int(eos));offs.append((end,len(ts)));end=len(ts)
        offs=np.array(offs);ts=np.array(ts)
        for p in (0,.001,.1,1):
            cs=np.where(rng.random(len(ts))<p,rng.choice([6,7],len(ts)),5);docs=[5,1,2,0,3,4]
            for world in (1,2,8):
                groups=window_plan(ts,cs,offs,docs,T,2,world);seen=Counter();expected=Counter();maxes=[]
                base_rows=[0]*world
                for j,d in enumerate(docs):
                    a,b=offs[d];b-=int(b>a and ts[b-1]==2);last=a
                    for left in range(a,b,max(1,T//2)):
                        hi=min(left+T,b);positions=[k for k in range(max(last,left+1),hi) if cs[k] in (6,7)];last=hi
                        if positions:
                            for k in positions:expected[left,k]+=1
                            base_rows[j%world]+=min(hi-left,((positions[-1]-left+128)//128)*128)
                        if hi==b:break
                for group in groups:
                    rows=0
                    for lo,start,cut in group:
                        ks=np.flatnonzero(np.isin(cs[start:cut],[6,7]))+start;assert len(ks)>0
                        for k in ks:seen[lo,k]+=1
                        rows+=cut-lo
                    maxes.append(rows)
                assert seen==expected and max(maxes)<=max(base_rows) and sum(maxes)==sum(base_rows)
                cases+=1
print(f'{cases} planner cases passed')
