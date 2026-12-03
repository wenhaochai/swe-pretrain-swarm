"""Measure inclusion-plan sensitivity to calibration-driven corpus thinning."""
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'data-v1-sibling-strata'))
from audit import audit, json, np, r


def subset(off,meta,fraction):
    count=max(1,round(len(off)*fraction))
    ix=np.linspace(0,len(off)-1,count,dtype=np.int64)
    assert ix[0]==0 and ix[-1]==len(off)-1 and np.all(np.diff(ix)>0)
    length=(off[:,1]-off[:,0])[ix]; end=np.cumsum(length)
    selected=np.column_stack((end-length,end)); assert np.array_equal(selected[:,1]-selected[:,0],length)
    return selected,tuple(np.asarray(field)[ix] for field in meta)


if __name__=='__main__':
    off=np.load('/data/train/offsets.npy',allow_pickle=False)
    meta,_,err=r.AsyncMetadataScanner('/data/train',len(off),timeout_s=900).join(); assert meta is not None,err
    for fraction in (.55,.75):
        selected,labels=subset(off,meta,fraction)
        for seed in (0,57,149):
            result=audit(selected,labels,seed)
            print(json.dumps(dict(fraction=fraction,docs=len(selected),**result)),flush=True)
