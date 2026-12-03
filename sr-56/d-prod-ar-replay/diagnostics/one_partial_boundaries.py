"""Fresh fixed pools: common prefixes bracketing the row tile and stock CTA boundaries."""
import sys
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parent))
from one_query_actual import torch,treatment,probe


if __name__=='__main__':
    torch.set_num_threads(1)
    panels={'tile':(8,1,67139),'cta':(128,4,90217)}
    mid,depth,seed=panels[sys.argv[1]]
    with treatment(True,2):
        for n in (mid-1,mid,mid+1): probe(depth,[1.],ordered=True,n=n,seed=seed,pool=mid+1)
