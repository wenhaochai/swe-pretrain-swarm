"""Three matched from-scratch updates on TRAIN only. No native codegen or dev score."""
import gzip
import hashlib
import json
import math
import sys
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parent))
import scoped
import torch
from torch.nn import functional as F
sys.path.append('/task')
from nanotb.score import assistant_spans, tool_args_spans, tool_call_spans

M = scoped.p.model


def windows():
    items=[]
    with gzip.open('/data/train/sessions.jsonl.gz','rt',encoding='utf-8') as src:
        for line in src:
            text=json.loads(line)['text']
            for lo,hi in tool_args_spans(text,tool_call_spans(text,assistant_spans(text))):
                arg=text[lo:hi].encode()
                if 0<len(arg)<40 and lo:
                    prefix=text[max(0,lo-40):lo].encode()[-(40-len(arg)):]
                    items.append((torch.tensor(list(prefix+arg)),len(prefix))); break
            if len(items)==9: return items
    raise ValueError('not enough eligible train windows')


def nll(net,item):
    ids,start=item
    h=net.hidden(ids[:-1],torch.tensor([0,len(ids)-1],dtype=torch.int32))
    return F.cross_entropy(net.lm_head(h[start-1:].float()),ids[start:],reduction='sum')


def run(items,budget,ckpt,site='mlp'):
    torch.manual_seed(5657)
    cfg=dict(M.CONFIG,loop_num_passes=1,hidden=32,inter=48,heads=2,kv_heads=1,head_dim=16,d_rel=4,
             rel_extent=16,sliding_window_size=16,vocab=256,checkpoint_loop=ckpt,split_checkpoint_loop=True)
    net=M.Inkling2Mini(cfg); net.init_weights(5657); opt=torch.optim.SGD(net.parameters(),lr=.04)
    probe=items[3:]; size=sum(len(ids)-start for ids,start in probe)
    def score():
        net.eval()
        with torch.no_grad(): val=sum(nll(net,i).item() for i in probe)/(math.log(2)*size)
        net.train(); return val
    binding,fn={'mlp':('_MLP_POST',M._mlp_and_sconv),'attn_post':('_ATTN_POST',M._attn_out_and_sconv)}[site]
    calls=[]; compiled=scoped.scoped(budget,calls,'aot',fn)
    losses=[]; bpb=[score()]; visits=[]
    for item in items[:3]:
        count=0
        def observed(*args):
            nonlocal count
            count+=1; return compiled(*args)
        with patch.object(M,binding,observed):
            loss=nll(net,item)/(len(item[0])-item[1]); loss.backward()
        visits.append(count); losses.append(loss.item())
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.); opt.step(); opt.zero_grad(set_to_none=True); bpb.append(score())
    assert calls and set(calls)=={budget} and all(v>=12 for v in visits)
    h=hashlib.sha256()
    for name,w in net.named_parameters(): h.update(name.encode()); h.update(w.detach().contiguous().view(torch.uint8).numpy().tobytes())
    row=dict(site=site,budget=budget,split_ckpt=ckpt,nll=losses,held_train_bpb=bpb,bytes=size,visits=visits,final_weights_sha256=h.hexdigest())
    print(json.dumps(row),flush=True); return row


if __name__=='__main__':
    torch.set_num_threads(1); items=windows()
    site=sys.argv[1] if len(sys.argv)>1 else 'mlp'
    candidate={'mlp':.75,'attn_post':.875}[site]; rows=[]
    for ckpt in (False,True):
        torch._dynamo.reset()
        for b in (1.,candidate):
            row=run(items,b,ckpt,site); rows.append(row)
            assert row['visits']==[18 if ckpt else 12]*3
    assert len({r['bytes'] for r in rows})==1
    for k in ('nll','held_train_bpb'):
        for vals in zip(*(r[k] for r in rows),strict=True):
            assert all(math.isfinite(v) for v in vals) and max(vals)-min(vals)<=.005
    assert len({r['final_weights_sha256'] for r in rows})==1, 'nonidentical final weights'
