"""Paired init, actual packed forward/backward, native save/load contract on CPU."""
import importlib.util
import json
import sys
import tempfile
from pathlib import Path

import torch
from tokenizers import Tokenizer,models

here=Path(__file__).resolve().parent
recipe=here/'recipe'
parent=here.parents[1]/'sr-12/exp04-a15m-qwen3-winner'
sys.path.insert(0,str(recipe))

def get(path,name):
    s=importlib.util.spec_from_file_location(name,path/'model.py');m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m

torch.set_num_threads(1)
a,b=get(parent,'control'),get(recipe,'treatment')
c=dict(b.CONFIG,vocab=256,hidden=64,inter=160,layers=6,heads=4,kv_heads=2,head_dim=16,seq_len=32768,eos_id=255,sliding_window_size=16)
u,v=(m.ParallelQwen3Winner(c) for m in (a,b));u.reset_parameters(0);v.reset_parameters(0)
sd=u.state_dict(); assert sum(k.endswith('o_proj.weight') for k in sd)==6
for k,t in v.state_dict().items():assert torch.equal(t,sd[k]*.25 if k.endswith('o_proj.weight') else sd[k]),k
ids=torch.arange(96);cu=torch.tensor([0,41,96],dtype=torch.int32);y=v.hidden(ids,cu,55);l=torch.nn.functional.cross_entropy(v.lm_head(y[:-1]).float(),ids[1:]);l.backward()
assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in v.parameters());assert all(h.o_proj.weight.grad.abs().sum()>0 for h in v.layers)
with tempfile.TemporaryDirectory() as td:
    root=Path(td);tok=Tokenizer(models.WordLevel({'test':0,'[UNK]':1},unk_token='[UNK]'));tok.save(str(root/'tokenizer.json'))
    torch.save(v.state_dict(),root/'model.pt');(root/'config.json').write_text(json.dumps(dict(model=c,tokenizer_path=str(root/'tokenizer.json'))))
    m=b.load(td,'cpu');x=ids.reshape(2,48).clone();x[0,20]=255;z=m.logits(x);x2=x.clone();x2[0,:20]=23;x2[1,31:]=45
    alt=m.logits(x2);assert torch.equal(z[0,21:],alt[0,21:]) and torch.equal(z[1,:31],alt[1,:31]);assert torch.equal(z,m.logits(x))
    m2=b._M(v,tok,'cpu',32768);assert torch.equal(z,m2.logits(x));assert m.detokenize(m.tokenize('test'))=='test'
print('Six layers: exact init delta; finite packed backward; native save/reload; causal, EOS isolation and stateless CPU checks passed.')
