"""Check explicit anchor patch against eager hooks and plain model. No data or archive access."""
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
from unittest.mock import patch

import torch

HERE=Path(__file__).resolve().parent
SRC=HERE.parent/'ink18-system-macro-60m/recipe/model.py'

def load(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m

def run(mod,kind,ids,cu,ck=False,split=False):
    cfg=dict(vocab=127,hidden=64,inter=192,layers=12,heads=4,kv_heads=2,head_dim=16,seq_len=64,sliding_window_size=16,d_rel=8,rel_extent=16,loop_start=3,loop_end=9,loop_num_passes=1,n_layers_per_attn_res_block=3,checkpoint_loop=ck,split_checkpoint_loop=split,xsa_mode='none',depth_heads=1,unit_sconv=False)
    torch.manual_seed(49);m=mod.Inkling2Mini(cfg);m.init_weights(49);m.set_dropout(0.)
    orig=mod._MLP_POST;x0=[]
    def capture(_,args):x0.append(args[0].float())
    def hooked(x,*args):return orig(x+.08*x0[0],*args)
    if kind=='hooks':m.layers[0].register_forward_pre_hook(capture)
    with patch.object(mod,'_MLP_POST',hooked if kind=='hooks' else orig):
        h=m.hidden(ids,cu,33);out=torch.nn.functional.linear(h,m.lm_head.weight.to(h.dtype)).float()
        (out*torch.randn_like(out)).sum().backward()
    grads={k:v.grad.detach().clone() for k,v in m.named_parameters() if v.grad is not None}
    return out.detach(),grads

def main():
    torch.set_num_threads(1);src_hash=hashlib.sha256(SRC.read_bytes()).hexdigest();assert src_hash=='9db485330ae5bf053ebd5019c4877c992a08ade4a4216da90018524c367a9b15'
    base=load('eager_base',SRC)
    ids=torch.randint(0,127,(54,),generator=torch.Generator().manual_seed(123));cu=torch.tensor([0,1,21,54],dtype=torch.int32)
    ref,rg=run(base,'hooks',ids,cu);plain,pg=run(base,'plain',ids,cu)
    contrast=float((ref-plain).abs().max());assert contrast>0 and not torch.equal(rg['embed.weight'],pg['embed.weight'])
    records={}
    candidate=load('explicit_anchor',Path(sys.argv[1]))
    for name,ck,split in [('ordinary',False,False),('whole',True,False),('split',True,True)]:
        out,grads=run(candidate,'explicit',ids,cu,ck,split);assert grads.keys()==rg.keys()
        forward=float((ref-out).abs().max());errors={k:float((v-rg[k]).abs().max()) for k,v in grads.items()};worst=max(errors.values());assert forward==0 and worst==0,(name,forward,worst,max(errors,key=errors.get))
        records[name]=dict(logits_max_abs=forward,gradient_max_abs=worst,gradient_tensors=len(grads))
    print(json.dumps(dict(model_sha256=src_hash,document_lengths=[1,20,33],plain_logit_contrast=contrast,checkpoint_paths=records),indent=2))

if __name__=='__main__':main()
