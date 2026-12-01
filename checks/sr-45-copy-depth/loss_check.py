"""Check the sparse diagnostic loss against native full-logit scoring, without a checkpoint."""
import argparse
import json
from pathlib import Path
import sys
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from pair import old,new,cost


class Fixture:
    special_tokens={'<tool_call>':30,'</tool_call>':31}
    eos_id=32
    pb=[bytes([65+i%26]) for i in range(48)]


@torch.no_grad()
def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--report',type=Path,required=True);a=ap.parse_args(); torch.manual_seed(91); torch.set_num_threads(1)
    tok=Fixture(); pre=[x for i in range(12) for x in (2,i+4)]; ids=torch.tensor(pre+[30]+pre+[31]); z=torch.randn(len(ids),len(tok.pb))*2
    net=old.Bonus();net.net[-1].weight.normal_(std=.1);net.net[-1].bias.fill_(-1); res={}; cands=[]
    for name,mod in [('five',old),('ten',new)]:
        p,cc,ff=mod.candidates(ids,tok); ok=p+1<len(ids); p=torch.tensor(p[ok]); c=torch.tensor(cc[ok]);f=torch.tensor(ff[ok]); target=ids[p+1,None]; zz=z[p];feat,lse,_=mod.enrich(zz,c,f);hit=(c==target)&(f[:,:,0]!=0)
        sparse=cost(net,feat,zz.gather(1,target)-lse,hit)
        full=mod.apply_bonus(ids,tok,z,net); ce=lambda l:torch.nn.functional.cross_entropy(l.double(),target[:,0],reduction='none'); actual=ce(full[p])-ce(zz); err=float((actual-sparse).abs().max());assert err<3e-6 and hit.any() and not hit.all(1).any() and (~hit.any(1)).any()
        res[name]=dict(rows=len(p),hits=int(hit.any(1).sum()),max_err_nats=err); cands.append(c)
    assert not torch.equal(*cands)
    with a.report.open('x') as f:json.dump(res,f,indent=2);f.write('\n')
    print(res)


if __name__=='__main__': main()
