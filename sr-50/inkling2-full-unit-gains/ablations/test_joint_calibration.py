"""Check calibration gates, menu order, and exact-byte NLL against independent CE."""
from pathlib import Path
from types import SimpleNamespace
import sys
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
from joint_calibration import choices,grid,TAUS,UNIT


def test_calibration():
    live=np.ones((4,len(TAUS))); other=live+.1; other[:,0]=.9
    assert choices({'live':live,'other':other},[1]*4)=={'sequential':('live',UNIT),'joint':('other',0)}
    other[1::2,0]=1.11
    assert choices({'live':live,'other':other},[1]*4)==dict.fromkeys(('joint','sequential'),('live',UNIT))
    assert choices({'live':live,'tie':live},[1]*4)==dict.fromkeys(('joint','sequential'),('live',UNIT))
    torch.manual_seed(5); emb=torch.randn(8,4); w=torch.randn(8,4)
    m=SimpleNamespace(eval=lambda:None,hidden=lambda ids,*args:emb[ids],lm_head=SimpleNamespace(weight=w))
    ids=np.array([0,2,4,6,1]); pos=np.array([1,2,4]); batch=[(ids,5,pos),(ids[::-1].copy(),5,pos)]
    got=grid(m,batch,TAUS); ref=[]
    for arr,_,p in batch:
        logits=emb[arr[p-1]]@w.T; labels=torch.from_numpy(arr[p]);ref.append([torch.nn.functional.cross_entropy(logits/t,labels,reduction='sum').item() for t in TAUS])
    np.testing.assert_allclose(got,ref,rtol=2e-6)


if __name__=='__main__':
    test_calibration();print('Menu divergence, parity veto, ties and all 21 CE temperatures passed.')
