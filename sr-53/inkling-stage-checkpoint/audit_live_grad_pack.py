"""Map observed small one-pass backward coverage by parameter name to staged bucket shapes."""
import argparse
from pathlib import Path
import sys
from types import SimpleNamespace

import torch
import torch.nn.functional as F


def main(root):
    sys.path[:0]=[str(root),str(Path(__file__).resolve().parent)]
    import train as tr
    from test_grad_pack import reference,selective
    sys.argv=['train.py','--data','unused','--out','unused'];args=tr.parse();v=args.target_vocab
    cfg=tr._build_inkling_cfg(args,v,v-12,v-11,32768)
    with torch.device('meta'):
        full=tr.M.Inkling2Mini(cfg);opt=tr.OZ.ShardedInklingMuonH(full,rank=0,world=8)
    by_id={id(p):n for n,p in full.named_parameters()}
    staged={by_id[id(opt.muon_params[i])]:(key,opt.has_padding[key]) for key,idx in opt.groups.items() for i in idx}
    small=dict(cfg,vocab=512,bos_id=500,eos_id=501,hidden=64,heads=4,kv_heads=2,head_dim=16,inter=128,d_rel=8,rel_extent=17,sliding_window_size=16,seq_len=32)
    m=tr.M.Inkling2Mini(small);m.init_weights(53);picker=tr.OZ.ShardedInklingMuonH(m,rank=0,world=8);ref=reference(root)
    ids=torch.arange(32);cu=torch.tensor([0,12,32],dtype=torch.int32);torch.set_num_threads(1)
    for ckpt in (False,True):
        m.zero_grad(set_to_none=True);m.c['checkpoint_loop']=ckpt
        h=m.hidden(ids,cu,20);F.cross_entropy(F.linear(h.float(),m.lm_head.weight),ids.roll(-1)).backward()
        live={n for n,p in m.named_parameters() if p.grad is not None};assert staged.keys() <= dict(m.named_parameters()).keys()
        def packed(fn):
            group={k:torch.full_like(buf,float('nan')) for k,buf in picker.g_tot_buf.items()}
            fn(SimpleNamespace(groups=picker.groups,has_padding=picker.has_padding,g_tot_buf=group,muon_params=picker.muon_params,is_transposed=picker.is_transposed));return group
        a,b=packed(ref),packed(selective);assert all(torch.equal(a[k],b[k]) and torch.isfinite(b[k]).all() for k in a)
        rows=[(n,k) for n,(k,pad) in staged.items() if pad];skip=sum(4*k[0]*k[1] for n,k in rows if n in live)
        print(f'checkpoint={ckpt} muon={len(staged)} padded_bucket_real_rows={len(rows)} present_in_padded={sum(n in live for n,k in rows)} avoided_clear_bytes_at_staged_shape={skip} missing_muon={sorted(staged.keys()-live)}')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('source',type=Path);a=p.parse_args();main(a.source.resolve())
