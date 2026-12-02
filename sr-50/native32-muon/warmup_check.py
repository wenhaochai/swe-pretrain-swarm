"""Two Gloo ranks: compare actual warm-up/reset then replay vs fresh optimizer/model."""
import inspect
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
import torch.distributed as dist

sys.path.insert(0,str(Path(__file__).resolve().parent))
from distributed_check import M, T, production_functions


def identical(a,b):
    if isinstance(a,torch.Tensor): assert torch.equal(a,b)
    elif isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a: identical(a[k],b[k])
    elif isinstance(a,(list,tuple)):
        assert len(a)==len(b)
        for x,y in zip(a,b): identical(x,y)
    else: assert a==b


def main(out):
    torch.set_num_threads(1); dist.init_process_group('gloo'); rank=dist.get_rank(); assert dist.get_world_size()==2
    device=torch.device('cpu'); n=32; src=T.load_tokens('/data/train'); cfg=dict(M.CONFIG,hidden=16,inter=32,layers=1,heads=2,kv_heads=2,head_dim=8)
    opts=[]; models=[]; arms=[]; loaders=[]
    class Replay:
        step=0
        def next(self,device):
            pair=torch.tensor(np.array(src[self.step*2*n:(self.step+1)*2*n],dtype=np.int64)).reshape(2,n); self.step+=1
            self.uniq=pair.unique(); cu,mx=M.doc_boundaries(pair[rank:rank+1]); return pair[rank],cu,mx
    co,si=M.rope_tables(n,8,cfg['rope_theta'],device)
    for _ in range(2):
        model=M.Qwen3(cfg); model.init_weights(0); opt=T.MuonH(model); loader=Replay()
        arms.append(production_functions()(model,opt,loader,device,1,n,co,si,SimpleNamespace(sparse_embed_reduce=True,ce_chunk=7)))
        opts.append(opt); models.append(model); loaders.append(loader)
    source=inspect.getsource(T.main); block=source[source.index('    init_model = '):source.index('    del init_model')]
    env=dict(vars(T)); exec('def warm(model,opt,loader,device,fwd_bwd,wait):\n'+block,env)
    with patch.object(torch.cuda,'synchronize',lambda:None): env['warm'](models[0],opts[0],loaders[0],device,*arms[0])
    identical(models[0].state_dict(),models[1].state_dict()); identical(opts[0].state_dict(),opts[1].state_dict()); assert all(p.grad is None for p in models[0].parameters())
    assert loaders[0].step==2; loaders[0].step=0; losses=[]
    for (fwd,wait),loader,opt in zip(arms,loaders,opts):
        loss=fwd(*loader.next(device)); opt.step(.01,.004,wait); losses.append(loss.detach())
    identical(*losses); identical(models[0].state_dict(),models[1].state_dict()); identical(opts[0].state_dict(),opts[1].state_dict())
    dist.barrier()
    if rank==0:
        result=dict(ranks=2,zero_lr_warmup_steps=2,post_reset_parameters_exact=True,post_reset_optimizer_exact=True,gradients_cleared=True,replayed_first_loss_exact=True,first_update_parameters_and_optimizer_exact=True,device='cpu')
        with out.open('x') as f: json.dump(result,f,indent=2); f.write('\n')
        print(result,flush=True)
    dist.destroy_process_group()


if __name__=='__main__': main(Path(sys.argv[1]))
