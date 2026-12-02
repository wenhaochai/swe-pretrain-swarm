"""Check both native block layouts under CPU AOTAutograd; not a CUDA kernel test."""
import json
from pathlib import Path
import sys

import torch
from torch.nn import functional as F
sys.path.insert(0,str(Path(__file__).resolve().parent/'recipe'))
import model as M


def step(net,x):
    net.zero_grad(set_to_none=True)
    cu,mx=M.doc_boundaries(x[None]); rope=M.rope_tables(len(x),8,net.c['rope_theta'],'cpu')
    h=net.hidden(x,*rope,cu,mx)
    logits=(h@net.lm_head.weight.bfloat16().T).float()
    loss=F.cross_entropy(logits[:-1],x[1:]); loss.backward()
    grads={k:p.grad.detach().clone() for k,p in net.named_parameters()}
    return logits.detach(),grads


def main():
    torch.set_num_threads(1)
    cfg=dict(M.CONFIG,vocab=256,hidden=32,inter=96,heads=4,kv_heads=4,head_dim=8)
    net=M.Qwen3(cfg); net.init_weights(47); assert [b.parallel for b in net.layers]==[True]+[False]*5
    x=torch.arange(24); y=x[:16].flip(0)
    eager=[step(net,z) for z in (x,y)]
    M.compile_blocks(backend='aot_eager',fullgraph=True)
    rows=[]
    for z,(ref,grads) in zip((x,y,x),(eager[0],eager[1],eager[0])):
        actual,g=step(net,z); assert g.keys()==grads.keys()
        assert torch.equal(actual,ref) and all(torch.equal(g[k],v) for k,v in grads.items())
        rows.append(dict(tokens=len(z),gradients=len(g),forward_exact=True,backward_exact=True))
    print(json.dumps(rows))


if __name__=='__main__': main()
