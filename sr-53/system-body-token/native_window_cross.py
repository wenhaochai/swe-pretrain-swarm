"""Train-only crossed codec × fixed checkpoint losses on native judge windows."""
import math, sys
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
code, root = sys.argv[1:]; root = Path(root); sys.path.insert(0,code)
import train as tr
from nanotb import bpb
from nanotb.score import load_model, assistant_spans, tool_call_spans, tool_args_spans, model_output_mask, span_bytes
from nanotb.appl import decode_offsets

names = ['off2','on2','off3','on3']
models = [load_model(code,str(root/n),'cpu') for n in names]
assert all((root/n/'custom_tok.json').read_bytes()==(root/'paired_train_codec.json').read_bytes() for n in names)
models[0].tok._split_system = lambda text:([],text)
assert models[1].tok.system_bodies
assert all(bpb.window_len(m,1024)==1024 and m.bos_id is None for m in models)
src,off = tr.load_source_tokens('/data/train'); dec = tr.SourceDecoder('/data/tokenizer/tokenizer.json')
rows=[]; counts=np.zeros((2,3),np.int64); bytes_per_repo=[]; calls=0
with torch.inference_mode():
    for j in np.load(root/'eval_ids.npy'):
        text,b,e=dec.decode_body(src,*map(int,off[j]));text=('<|begin_of_text|>' if b else '')+text+('<|end_of_text|>' if e else '')
        spans=tool_args_spans(text,tool_call_spans(text,assistant_spans(text))); calls+=len(spans)
        bytes_per_repo.append(span_bytes(text,spans)); ref_ids=ref_bounds=None; bits=np.zeros((2,4))
        for c,codec in enumerate(models[:2]):
            ids=codec.tokenize(text); bounds=decode_offsets(codec,ids,text); assert bounds is not None
            ix=np.flatnonzero(model_output_mask(text,bounds,spans)); z=torch.as_tensor(ids)
            if c==0: ref_ids=z[ix]; ref_bounds=bounds[ix]
            else: assert torch.equal(z[ix],ref_ids) and np.array_equal(bounds[ix],ref_bounds)
            seen=0; windows=bpb.plan(len(ids),1024,None,ids[0]); counts[c]+=[len(ids),len(windows),len(ix)]
            for lo,hi,s,prepend in windows:
                assert not prepend
                a=ix[ix.searchsorted(max(s,lo+1)):ix.searchsorted(hi)]
                if not len(a): continue
                # Full judge input; gather only positions predicting ranked targets.
                for k,m in enumerate(models):
                    logits=m.logits(z[None,lo:hi])[0,a-lo-1].float()
                    assert torch.isfinite(logits).all()
                    bits[c,k]+=F.cross_entropy(logits,z[a],reduction='none').double().sum().item()/math.log(2)
                seen+=len(a)
            assert seen==len(ix)
        rows.append(bits)
B=np.asarray(bytes_per_repo); X=np.stack(rows); draws=np.random.default_rng(5321).integers(len(B),size=(3000,len(B)))
print('docs,calls,bytes',len(B),calls,B.sum(),'token/window/target counts off,on',counts.tolist(),flush=True)
print('rows=score off/on; columns=train off2,on2,off3,on3', (X.sum(0)/B.sum()).round(7).tolist())
for k in (0,2):
    for label,d in [('native diagonal',X[:,1,k+1]-X[:,0,k]),('score on-off, off trained',X[:,1,k]-X[:,0,k]),('score on-off, on trained',X[:,1,k+1]-X[:,0,k+1])]:
        print(names[k],label,round(d.sum()/B.sum(),7),np.quantile(d[draws].sum(1)/B[draws].sum(1),[.025,.975]).round(7).tolist(),'repo wins',int((d<0).sum()))
