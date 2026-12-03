"""Compare executed pre replay work at the same shape as the saved-storage test."""
import ast
import json
import sys
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parent))
from phase_mm import measure,torch


def pre_macs(r):
    total=0
    for label,count in r['replay_shapes'].items():
        phase,op,shapes=label.split(' ',2)
        if phase!='phase:replay:pre': continue
        assert op=='aten::mm'
        (m,k),(kk,v)=ast.literal_eval(shapes); assert k==kk
        total+=count*m*k*v
    return total


if __name__=='__main__':
    n=int(sys.argv[1]); d=256; torch.set_num_threads(1); rows=[]
    for skip in (None,4,5):
        torch._dynamo.reset(); r=measure((.75,.875,.875,.875),'pre+post',n,d,skip)
        r.update(n=n,d=d,pre_skip=skip,pre_replay_macs=pre_macs(r)); rows.append(r)
        print(json.dumps(r),flush=True)
    base=rows[0]; counts=lambda r:{k:v for k,v in r['matrix_calls'].items() if k!='phase:replay:pre'}
    for r in rows[1:]:
        assert r['output_gradient_digest']==base['output_gradient_digest'] and counts(r)==counts(base)
        assert r['total']<base['total'] and r['pre_replay_macs']<base['pre_replay_macs']
