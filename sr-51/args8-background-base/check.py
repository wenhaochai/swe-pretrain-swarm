"""Small explicit leave-fold-out reference; no corpus access."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import numpy as np
from probe import evaluate,fold,costs


def check():
    rng=np.random.default_rng(831); rows={}; allc=np.zeros((4,5),np.int64); b={}
    for i in range(36):
        k=f'org/repo{i}'; a=rng.integers(0,12,5); a[i%5]=0
        rows[k]=[a,int(a.sum()*3)]; b[k]=a+rng.integers(0,52,5); allc[fold(k)]+=b[k]
    r=evaluate(rows,allc)
    for row in r['folds']:
        f=row['fold']; train=[k for k in rows if fold(k)!=f]; test=[k for k in rows if fold(k)==f]
        ah=sum(rows[k][0] for k in train); bh=sum(b[k] for k in train); total=ah.sum()+40
        u=(ah+8)/total; p=(ah+40*(bh+1)/(bh.sum()+5))/total
        for key,prob in [('uniform_bpb',u),('background_bpb',p)]:
            expected=sum(sum(-n*np.log2(prob[t]) for t,n in enumerate(rows[k][0])) for k in test)/sum(rows[k][1] for k in test)
            np.testing.assert_allclose(row[key],expected)
        np.testing.assert_allclose(sum(row['delta_by_fit_count']),row['delta_bpb'])
    u,p=costs(np.array([0,2,3]),np.full(3,8)); np.testing.assert_allclose(u,p)
    print('synthetic matched mass, explicit fold exclusion, and weighted BPB checks passed')

if __name__=='__main__':check()
