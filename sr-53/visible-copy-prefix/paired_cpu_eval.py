"""Score the same sampled complete short tool arguments for all CPU arms, on train sessions not used for fitting."""
import gzip,itertools,json,math,sys
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
sys.path.append('/task')
from nanotb.score import load_model,assistant_spans,tool_call_spans,tool_args_spans
from nanotb.appl import decode_offsets
code,runroot=sys.argv[1:]; root=Path(runroot); m=load_model(code,str(root/'parent0'),'cpu'); rng=np.random.default_rng(5312)
samples=[]
with gzip.open('/data/train/sessions.jsonl.gz','rt') as f:
    for di,line in enumerate(itertools.islice(f,32,96)):
        s=json.loads(line)['text']; z=m.tokenize(s); o=decode_offsets(m,z,s); assert o is not None
        last=np.maximum(o[:,1]-1,o[:,0]); spans=tool_args_spans(s,tool_call_spans(s,assistant_spans(s))); pool=[]
        for a,b in spans:
            ix=np.arange(np.searchsorted(last,a),np.searchsorted(last,b)); ix=ix[o[ix,1]>o[ix,0]]
            if len(ix) and ix[-1]-ix[0]<256 and ix[0]>=256: pool.append((ix,len(s[a:b].encode())))
        for j in rng.choice(len(pool),size=min(4,len(pool)),replace=False):
            ix,size=pool[j]; lo=int(ix[0])-256; samples.append((di,z[lo:int(ix[-1])+1],ix-lo,size))
byarm={}
for name in ('parent0','visible0','parent1','visible1'):
    assert (root/name/'custom_tok.json').read_bytes()==(root/'paired_train_codec.json').read_bytes(); model=load_model(code,str(root/name),'cpu'); rows=np.zeros((64,3),np.float64)
    with torch.inference_mode():
        for di,z,ix,size in samples:
            ids=torch.tensor(z); logits=model.logits(ids[None,:-1])[0]; bits=F.cross_entropy(logits[ix-1].float(),ids[ix],reduction='sum').item()/math.log(2); rows[di]+=[bits,size,len(ix)]
    byarm[name]=rows; v=rows.sum(axis=0); print(name,'calls',len(samples),'bytes',int(v[1]),'arg_tokens',int(v[2]),'sampled_train_BPB',v[0]/v[1],flush=True)
for seed in ('0','1'):
    a=byarm['parent'+seed]; b=byarm['visible'+seed]; ix=a[:,1]>0; diffs=(b[ix,0]-a[ix,0])/a[ix,1];print('seed',seed,'sessions improved',int((diffs<0).sum()),'of',len(diffs),'pooled_delta',(b[:,0]-a[:,0]).sum()/a[:,1].sum())
