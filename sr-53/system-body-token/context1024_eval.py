"""Train-only macro ablation: score identical suffix histories relative to the first system EOT."""
import math,sys
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
code,root,window=sys.argv[1:]; stride=int(window)//2; assert int(window) in (512,1024);root=Path(root);sys.path.insert(0,code);import train as tr
from nanotb.score import load_model, assistant_spans,tool_call_spans,tool_args_spans,model_output_mask,span_bytes
from nanotb.appl import decode_offsets
src,off=tr.load_source_tokens('/data/train'); dec=tr.SourceDecoder('/data/tokenizer/tokenizer.json'); names=['off0','on0','off1','on1']; ms=[]
for name in names:
    assert (root/name/'custom_tok.json').read_bytes()==(root/'paired_train_codec.json').read_bytes()
    m=load_model(code,str(root/name),'cpu');ms.append(m)
    if name.startswith('off'): m.tok._split_system=lambda text:([],text)
assert ms[1].tok.system_bodies
rows=[]
with torch.inference_mode():
    for j in np.random.default_rng(5316).choice(np.arange(576,len(off)),24,replace=False):
        s,b,e=dec.decode_body(src,*map(int,off[j]));s=('<|begin_of_text|>' if b else '')+s+('<|end_of_text|>' if e else '')
        suf=None; targets=None; a=tool_args_spans(s,tool_call_spans(s,assistant_spans(s)))
        for m in ms[:2]:
            z=m.tokenize(s);o=decode_offsets(m,z,s);assert o is not None
            cut=z.index(m.tok.special_tokens['<|eot_id|>']); t=np.flatnonzero(model_output_mask(s,o,a))-cut; assert not len(t) or t.min()>0
            if suf is not None: assert z[cut:]==suf and np.array_equal(t,targets)
            suf=z[cut:];targets=t
        row=np.zeros(7);row[:3]=len(a),len(targets),span_bytes(s,a)
        visited=0
        for p in range(1,len(suf),stride):
            ix=targets[targets.searchsorted(p):targets.searchsorted(p+stride)]
            if not len(ix):continue
            visited+=len(ix)
            lo=max(0,p-stride); x=torch.tensor(suf[lo:ix[-1]]); y=torch.tensor([suf[i] for i in ix]); pred=ix-lo-1
            for k,m in enumerate(ms):row[3+k]+=F.cross_entropy(m.logits(x[None])[0,pred].float(),y,reduction='sum').item()/math.log(2)
        assert visited==len(targets)
        rows.append(row)
arr=np.asarray(rows);v=arr.sum(0);print('docs, calls/targets/bytes',len(arr),v[:3].astype(int).tolist(),'BPB',dict(zip(names,(v[3:]/v[2]).round(7))),flush=True)
draw=np.random.default_rng(5317).integers(len(arr),size=(3000,len(arr)))
for k in [3,5]:
    d=arr[:,k+1]-arr[:,k]; print('on minus off',round(d.sum()/v[2],7),'conditional session bootstrap',np.quantile(d[draw].sum(1)/arr[draw,2].sum(1),[.025,.975]).round(7).tolist(),'session wins',int((d<0).sum()))
