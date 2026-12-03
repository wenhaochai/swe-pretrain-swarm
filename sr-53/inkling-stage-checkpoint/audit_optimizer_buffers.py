"""Size named, persistent optimizer buffers at submission geometry, without CUDA or data."""
import argparse
import json
import os
from pathlib import Path
import sys

import torch


def main(root):
    sys.path.insert(0,str(root));import train as tr
    sys.argv=['train.py','--data','unused','--out','unused'];args=tr.parse()
    v=args.target_vocab;cfg=tr._build_inkling_cfg(args,v,v-12,v-11,32768)
    os.environ['NANOTB_CPU_BF16_TEST']='1'  # select the same w_act_tot/head_act_pad dtype on meta
    def size(t):return t.numel()*t.element_size()
    with torch.device('meta'):
        model=tr.M.Inkling2Mini(cfg)
        for rank in (0,7):
            opt=tr.OZ.ShardedInklingMuonH(model,rank=rank,world=8,emb_wd=args.emb_wd)
            fields={k:sum(map(size,getattr(opt,k).values())) for k in
                    ('P_sh','buf_sh','v_bufs','valid_mask_sh','w_act_tot','g_tot_buf','g_sh_buf')}
            fields.update({k:size(getattr(opt,k)) for k in ('head_act_pad','head_sh','h_mu_sh','h_nu_sh','g_head_sh','adam_flat_buf','_sched_gpu')})
            # These are independently allocated base tensors. Do not add param views into them.
            padding=sum((len(opt.padded_idx[k])-len(idx))*k[0]*k[1] for k,idx in opt.groups.items())
            elements=sum(p.numel() for p in opt.muon_params)
            assert fields['w_act_tot']==2*(elements+padding) and fields['g_tot_buf']==4*(elements+padding)
            print(json.dumps(dict(rank=rank,named_buffer_bytes=fields,total_bytes=sum(fields.values()),muon_elements=elements,muon_pad_elements=padding)))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('source',type=Path);a=p.parse_args();main(a.source.resolve())
