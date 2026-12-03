"""Does the sigmoid-backward control survive optimizer steps? Reduced CPU TRAIN only.
All arms start from the same initialization and use identical full-split policy.
"""
import hashlib
import json
import math
from pathlib import Path
import sys
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parent))
from fit import M,nll,torch,windows
from gate_decomp import compiled


def digest(net):
    h=hashlib.sha256()
    for name,w in net.named_parameters():
        h.update(name.encode()); h.update(w.detach().contiguous().view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def run(items,d,mode,b):
    torch.manual_seed(5657)
    cfg=dict(M.CONFIG,loop_num_passes=1,hidden=d,inter=3*d,heads=4,kv_heads=2,head_dim=d//4,d_rel=8,
             rel_extent=16,sliding_window_size=16,vocab=256,checkpoint_loop=True,split_checkpoint_loop=True)
    net=M.Inkling2Mini(cfg); net.init_weights(5657); opt=torch.optim.AdamW(net.parameters(),lr=.0005)
    ev=[]; fn=M._attn_out_and_sconv if mode=='eager' else compiled(b,mode=='native',ev)
    size=sum(len(ids)-s for ids,s in items[3:]); steps=[]
    for item in items[:3]:
        with patch.object(M,'_ATTN_POST',fn):
            loss=nll(net,item)/(len(item[0])-item[1]); loss.backward()
        grads=hashlib.sha256()
        for name,w in net.named_parameters():
            if w.grad is not None:
                assert torch.isfinite(w.grad).all(); grads.update(name.encode()); grads.update(w.grad.contiguous().view(torch.uint8).numpy().tobytes())
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.); opt.step(); opt.zero_grad(set_to_none=True)
        net.eval()
        with torch.no_grad(): score=sum(nll(net,i).item() for i in items[3:])/(math.log(2)*size)
        net.train(); steps.append(dict(loss=loss.item(),held_train_bpb=score,weights=digest(net),grads=grads.hexdigest()))
    if mode!='eager': assert ev and set(ev)=={int(mode=='native')},ev
    row=dict(d=d,mode=mode,budget=b,bytes=size,steps=steps,backward_sigmoid_nodes=ev);print(json.dumps(row),flush=True);return row


if __name__=='__main__':
    torch.set_num_threads(1); items=windows(); rows=[]
    for mode,b in (('eager',None),('ordinary',1.),('ordinary',.875),('native',1.),('native',.875)):
        torch._dynamo.reset();rows.append(run(items,128,mode,b))
    assert all(r['bytes']==rows[0]['bytes'] for r in rows)
    assert rows[1]['steps']==rows[2]['steps'] and rows[3]['steps']==rows[4]['steps'], 'budget-dependent trajectory'
