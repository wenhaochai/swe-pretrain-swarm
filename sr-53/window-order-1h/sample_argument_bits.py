"""Design-weighted estimate of full-call held-train bits under judge-style windows."""
import gzip,itertools,json,sys
import numpy as np
import torch
sys.path.append('/task')
from nanotb.score import assistant_spans,tool_call_spans,tool_args_spans,model_output_mask,span_bytes,load_model
from nanotb.bpb import plan,window_len,_bits_of,token_bits
code,base,other,source,start,stop=sys.argv[1:]
models=[load_model(code,k,'cpu') for k in (base,other)]
rng=np.random.default_rng(53); rows=[]; actual=0
with torch.inference_mode(),gzip.open(source,'rt') as fh:
    for j,line in enumerate(itertools.islice(fh,int(start),int(stop))):
        text=json.loads(line)['text']; spans=tool_args_spans(text,tool_call_spans(text,assistant_spans(text))); nbytes=span_bytes(text,spans)
        ids=models[0].tokenize(text); offs=np.asarray(models[0].token_offsets(text)); idx=np.flatnonzero(model_output_mask(text,offs,spans)); idx=idx[idx>0]
        if not len(idx): continue
        sampled=np.sort(rng.choice(idx,min(32,len(idx)),replace=False)); actual+=len(sampled); bits=np.zeros(2); counted=0
        for lo,hi,s,prepend in plan(len(ids),window_len(models[0]),models[0].bos_id,ids[0]):
            take=sampled[(sampled>=s)&(sampled<hi)]
            if not len(take): continue
            xt=torch.tensor(([models[0].bos_id] if prepend else [])+list(ids[lo:hi])); positions=torch.tensor(take-lo+int(prepend)-1); targets=xt[positions+1]; counted+=len(take)
            for k,model in enumerate(models):
                b=_bits_of(model.logits(xt[None])[0][positions],targets); bits[k]+=b.sum()
            if j==0 and counted==len(take):
                prefix=xt[:96].tolist(); pre=int(models[0].bos_id is not None and prefix[0]!=models[0].bos_id); xx=torch.tensor(([models[0].bos_id] if pre else [])+prefix); ref=token_bits(models[0],prefix,'cpu'); check=_bits_of(models[0].logits(xx[None])[0][pre:len(xx)-1],xx[pre+1:]); assert np.allclose(ref[1:],check,atol=2e-5)
        assert counted==len(sampled);rows.append([nbytes,*(bits*(len(idx)/len(sampled)))])
a=np.asarray(rows); d,b,c=a.sum(axis=0);rb=np.random.default_rng(0);z=a[rb.integers(len(a),size=(4000,len(a)))].sum(axis=1);print('sessions',len(a),'arg_bytes',int(d),'sampled_positions',actual,'adjacent',b/d,'interleaved',c/d,'delta',(c-b)/d,'paired_95',np.quantile((z[:,2]-z[:,1])/z[:,0],[.025,.975]).tolist(),flush=True)
