"""Train-only macro ablation: score identical suffix histories relative to the first system EOT."""
import math,sys
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
code,root=sys.argv[1:];root=Path(root);sys.path.insert(0,code);import train as tr
from nanotb.score import load_model, assistant_spans,tool_call_spans,tool_args_spans,model_output_mask,span_bytes
from nanotb.appl import decode_offsets
src,off=tr.load_source_tokens('/data/train'); dec=tr.SourceDecoder('/data/tokenizer/tokenizer.json'); names=['off0','on0','off1','on1']; ms=[]
for name in names:
    assert (root/name/'custom_tok.json').read_bytes()==(root/'paired_train_codec.json').read_bytes()
    m=load_model(code,str(root/name),'cpu');ms.append(m)
    if name.startswith('off'): m.tok._split_system=lambda text:([],text)
assert ms[1].tok.system_bodies
canon=tr.M.build_transducer_conjugate_tables(ms[0].tok,ms[0].tok.vocab_size)[2]
rows=[]
with torch.inference_mode():
    prev=np.random.default_rng(5316).choice(np.arange(576,len(off)),24,replace=False)
    for j in np.random.default_rng(5318).choice(np.setdiff1d(np.arange(576,len(off)),prev),24,replace=False):
        s,b,e=dec.decode_body(src,*map(int,off[j]));s=('<|begin_of_text|>' if b else '')+s+('<|end_of_text|>' if e else '')
        suf=None; targets=None; a=tool_args_spans(s,tool_call_spans(s,assistant_spans(s)))
        for m in ms[:2]:
            z=m.tokenize(s);o=decode_offsets(m,z,s);assert o is not None
            cut=z.index(m.tok.special_tokens['<|eot_id|>']); t=np.flatnonzero(model_output_mask(s,o,a))-cut; assert not len(t) or t.min()>0
            if suf is not None: assert z[cut:]==suf and np.array_equal(t,targets)
            suf=z[cut:];targets=t
        row=np.zeros(13);row[:3]=len(a),len(targets),span_bytes(s,a)
        for p in range(1,len(suf),256):
            ix=targets[targets.searchsorted(p):targets.searchsorted(p+256)]
            if not len(ix):continue
            lo=max(0,p-256); x=torch.tensor(suf[lo:ix[-1]]); y=torch.tensor([suf[i] for i in ix]); pred=ix-lo-1
            ci=canon[np.asarray(suf[lo:ix[-1]+1],dtype=np.int64)]; keys=(ci[:-1].astype(np.int64)<<16)|ci[1:]; _,first=np.unique(keys,return_index=True)
            present=np.ones(len(keys),dtype=bool);present[first]=False; hit=present[pred]
            row[3:5]+=[(~hit).sum(),hit.sum()]
            for k,m in enumerate(ms):
                nll=F.cross_entropy(m.logits(x[None])[0,pred].float(),y,reduction='none').double().numpy()/math.log(2)
                row[5+2*k:7+2*k]+=[nll[~hit].sum(),nll[hit].sum()]
        rows.append(row)
arr=np.asarray(rows);v=arr.sum(0);assert v[3]+v[4]==v[1]; print('docs, calls/targets/bytes',len(rows),v[:3].astype(int).tolist(),'absent/present',v[3:5].astype(int).tolist()); print('all-target BPB',dict(zip(names,v[5:].reshape(4,2).sum(1)/v[2])))
for k in [5,9]:
    d=v[k+2:k+4]-v[k:k+2]; print('on-minus-off contributions [absent,present]',(d/v[2]).tolist(),'bits per respective target',(d/v[3:5]).tolist())
