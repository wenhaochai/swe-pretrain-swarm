"""Measure /399 live gradient-slot coverage on short synthetic CPU windows."""
import argparse
from collections import Counter
from hashlib import sha256
from pathlib import Path
import sys

import torch
import torch.nn.functional as F


def main(source):
    for f,h in [('model.py','b15d1034add4823221888798cba2b762b56723cabd65a32c4a50bf6a08009ec1'),('optim_zero1.py','a079f526c810bb45a7ce4ad5cc57a1289ce56c8a70cf61df254468b5f11f61af')]:
        assert sha256((source/f).read_bytes()).hexdigest()==h
    sys.path[:0]=[str(source),str(Path(__file__).resolve().parent)]
    import model as m, optim_zero1 as oz
    from count_399_pack import counts
    from test_grad_pack import reference,selective
    torch.set_num_threads(1);torch.manual_seed(53)
    with torch.device('meta'):
        large=m.Inkling2Mini()
    rows={k:tuple(sorted(p.shape)) for k,p in large.named_parameters() if (k.startswith('layers.') and p.ndim==2) or k=='hydra_mem.proj.weight'}
    assert Counter(rows.values())==counts() and all(n%8 for n in counts().values())
    c=dict(m.CONFIG,hidden=64,inter=128,heads=4,kv_heads=1,head_dim=16,d_rel=4,vocab=128,bos_id=126,eos_id=127,seq_len=64,hydra_rows=128,hydra_head_dim=8)
    net=m.Inkling2Mini(c);net.init_weights(53);opt=oz.ShardedInklingMuonH(net,rank=0,world=8);pack=reference(source)
    for n,ends in [(41,(4,19)),(64,(31,))]:
        opt.zero_grads();ids=torch.randint(0,126,(n,));ids[list(ends)]=127;cu=torch.tensor([0,*[i+1 for i in ends],n],dtype=torch.int32)
        h=net.hidden(ids,cu,int(cu.diff().max()));F.cross_entropy(net.lm_head(h.float()),ids.roll(-1)).backward()
        live={k for k,p in net.named_parameters() if p.grad is not None};missing=rows.keys()-live
        for b in opt.g_tot_buf.values():b.fill_(float('nan'))
        pack(opt);expected={k:v.clone() for k,v in opt.g_tot_buf.items()}
        for b in opt.g_tot_buf.values():b.fill_(float('nan'))
        selective(opt);assert all(torch.isfinite(v).all() and torch.equal(v,expected[k]) for k,v in opt.g_tot_buf.items())
        print(f'N={n} present={len(rows)-len(missing)}/{len(rows)} staged_present_bytes={sum(4*r*s for k,(r,s) in rows.items() if k in live)} missing={sorted(missing)}')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('source',type=Path);a=p.parse_args();main(a.source.resolve())
