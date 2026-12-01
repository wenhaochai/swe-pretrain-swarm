"""Paired train-only scores without quotas by call size. Predict every scored target in each selected session once."""
import math,sys
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
code,root=sys.argv[1:3]; root=Path(root); sys.path.insert(0,code); import train as tr
from nanotb.score import load_model, assistant_spans,tool_call_spans,tool_args_spans, model_output_mask,span_bytes
from nanotb.appl import decode_offsets
src,off=tr.load_source_tokens('/data/train'); dec=tr.SourceDecoder('/data/tokenizer/tokenizer.json')
arms=('fraction_on','fraction_off') if sys.argv[3:]==['fraction'] else ('parent','visible','blanket')
names=[arm+str(seed) for seed in (0,1) for arm in arms]
models=[]
for name in names:
    assert (root/name/'custom_tok.json').read_bytes()==(root/'paired_train_codec.json').read_bytes()
    models.append(load_model(code,str(root/name),'cpu'))
rows=[]; ndocs=24; ids=np.random.default_rng(5314).choice(np.arange(576,len(off)),ndocs,replace=False)
with torch.inference_mode():
    for j in ids:
        s,b,e=dec.decode_body(src,*map(int,off[j])); s=('<|begin_of_text|>' if b else '')+s+('<|end_of_text|>' if e else '')
        tok=models[0]; z=tok.tokenize(s); offsets=decode_offsets(tok,z,s); assert offsets is not None
        args=tool_args_spans(s,tool_call_spans(s,assistant_spans(s))); targets=np.flatnonzero(model_output_mask(s,offsets,args)); assert not len(targets) or targets[0]>0
        row=np.zeros(3+len(names)); row[:3]=len(args),len(targets),span_bytes(s,args); visited=0
        for p in range(1,len(z),256):
            ix=targets[targets.searchsorted(p):targets.searchsorted(p+256)]
            if not len(ix): continue
            lo=max(0,p-256); x=torch.tensor(z[lo:ix[-1]]); y=torch.tensor(np.asarray(z)[ix]); pred=ix-lo-1
            for k,m in enumerate(models):
                loss=F.cross_entropy(m.logits(x[None])[0,pred].float(),y,reduction='sum'); row[3+k]+=loss.item()/math.log(2)
            visited+=len(ix)
        assert visited==len(targets); rows.append(row)
arr=np.asarray(rows); v=arr.sum(0); print('docs/calls/targets/bytes',len(arr),v[:3].astype(int).tolist()); print('BPB',dict(zip(names,(v[3:]/v[2]).round(7))))
rng=np.random.default_rng(5315); draws=rng.integers(len(arr),size=(3000,len(arr))); denom=arr[draws,2].sum(1)
for a,b in [(i,i+k) for i in (0,len(arms)) for k in range(1,len(arms))]:
    dif=arr[:,3+b]-arr[:,3+a]; dx=dif[draws].sum(1)/denom;print(names[b]+'-'+names[a],round(dif.sum()/v[2],7),'session bootstrap conditional on checkpoint',np.quantile(dx,[.025,.975]).round(7).tolist(),'sessions improved',int((dif<0).sum()))
