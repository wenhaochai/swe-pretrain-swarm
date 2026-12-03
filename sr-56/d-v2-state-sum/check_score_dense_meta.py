"""Compare fixed-shape metadata against both mounted helpers, on synthetic IDs only."""
from collections import Counter
import json
from pathlib import Path
import sys
sys.path[:0]=[str(Path(__file__).resolve().parent),'/opt/start/data_ref']
import torch
from torch.utils._python_dispatch import TorchDispatchMode
import model
from score_dense_meta import dense_meta


class Trace(TorchDispatchMode):
    def __init__(self):super().__init__();self.ops=Counter()
    def __torch_dispatch__(self,op,types,args=(),kwargs=None):
        self.ops[op._schema.name]+=1;return op(*args,**(kwargs or {}))


def main():
    torch.set_num_threads(1);cases=elements=0
    for b,t in ((0,4),(2,0),(1,1),(3,2),(2,7),(3,33),(1,4097),(2,16384),(1,32768)):
        x=torch.arange(b*t).reshape(b,t);ids=torch.empty((b,t,2),dtype=torch.long)[:,:,1]
        for mask in (x<0,x>=0,x%7<2,x%1021==19):
            ids.copy_(torch.where(mask,127,3))
            for ctx in (torch.no_grad,torch.inference_mode):
                with ctx():
                    cu,_=model.doc_boundaries(ids,127);ref=model.build_doc_meta(cu,b*t,16,0.37);tr=Trace()
                    with tr:out=dense_meta(ids,127,16,0.37)
                    assert not any(tr.ops['aten::'+k] for k in ('nonzero','item','_local_scalar_dense','searchsorted'))
                    assert len(out)==len(ref)==6
                    for a,c in zip(out,ref):
                        assert a.dtype==c.dtype and a.shape==c.shape and torch.equal(a.view(torch.int32),c.view(torch.int32));elements+=a.numel()
                    cases+=1
    print(json.dumps(dict(cases=cases,exact_meta_elements=elements,max_tokens=32768)))


if __name__=='__main__':main()
