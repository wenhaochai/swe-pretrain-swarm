"""Three paired CPU arms; all data is held-out TRAIN. Long calls are scored in successive context windows, not truncated."""
import gzip,itertools,json,math,sys
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
sys.path.append('/task')
from nanotb.score import load_model,assistant_spans,tool_call_spans,tool_args_spans
from nanotb.appl import decode_offsets
code,runroot=sys.argv[1:]; root=Path(runroot); ref=load_model(code,str(root/'parent0'),'cpu'); samples=[]
counts=np.zeros((3,3),dtype=int)
with gzip.open('/data/train/sessions.jsonl.gz','rt') as f:
    for group,start in enumerate((32,96)):
        if group==0: next(itertools.islice(f,start-1,start))
        rng=np.random.default_rng(5312+group)
        for di,line in enumerate(itertools.islice(f,64)):
            text=json.loads(line)['text']; z=ref.tokenize(text); o=decode_offsets(ref,z,text); assert o is not None
            last=np.maximum(o[:,1]-1,o[:,0]); spans=tool_args_spans(text,tool_call_spans(text,assistant_spans(text))); pools=[[],[]]
            for a,b in spans:
                ix=np.arange(np.searchsorted(last,a),np.searchsorted(last,b)); ix=ix[o[ix,1]>o[ix,0]]
                if len(ix) and ix[0]>=256: pools[int(ix[-1]-ix[0]>=256)].append((ix,len(text[a:b].encode())))
            for long,pool in enumerate(pools[:1] if group==0 else pools):
                bucket=group+long
                for j in rng.choice(len(pool),min(len(pool),1 if long else 4),replace=False):
                    ix,size=pool[j]; counts[bucket]+=[1,size,len(ix)]
                    for pos in range(int(ix[0]),int(ix[-1])+1,256):
                        target=ix[(ix>=pos)&(ix<pos+256)]
                        if len(target): samples.append((bucket,z[pos-256:int(target[-1])],target-pos+256,np.asarray(z)[target]))
print('short original, short fresh, long fresh: [calls,bytes,tokens]',counts.tolist(),flush=True)
for seed in ('0','1'):
    for arm in ('parent','visible','blanket'):
        name=arm+seed; assert (root/name/'custom_tok.json').read_bytes()==(root/'paired_train_codec.json').read_bytes(); model=load_model(code,str(root/name),'cpu'); bits=np.zeros(3)
        with torch.inference_mode():
            for g,x,i,y in samples:
                logits=model.logits(torch.tensor(x)[None])[0]; bits[g]+=F.cross_entropy(logits[i-1].float(),torch.as_tensor(y),reduction='sum').item()/math.log(2)
        print(name,'sampled BPB',np.round(bits/counts[:,1],7).tolist(),flush=True)
