"""Is adaptation necessary? Compare fixed temperatures and the submitted online mixture.
Use the reduced sr-54/tool-prior 960-step checkpoint, bypass its lexical prior for every arm.
python -I check_static.py /path/to/tool-prior/recipe CHECKPOINT /data START
"""
import gzip
import itertools
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch


def main(src,checkpoint,root,start):
    sys.path[:0] = [src,str(Path(__file__).resolve().parent/'recipe'),'/task']
    import model
    from confidence import apply_window, call_ranges
    from nanotb.bpb import plan
    from nanotb.score import assistant_spans,tool_call_spans,tool_args_spans,model_output_mask,span_bytes
    torch.set_num_threads(2); r=model.load(checkpoint,torch.device('cpu'))
    n=len(np.load(root/'train/offsets.npy',mmap_mode='r')); skip=set(np.linspace(0,n-1,96,dtype=np.int64))
    pre=set(np.random.default_rng((0,9911)).choice(n,128,replace=False)); avail=np.array([i for i in range(n) if i not in pre]); skip.update(avail[np.random.default_rng(1337).choice(len(avail),40,replace=False)])
    rng=np.random.default_rng(5440); rows=[]; enter=r.tok.token_to_id('<tool_call>'); resets={r.tok.token_to_id('</tool_call>'),r.eot_id,r.eos_id}
    with gzip.open(root/'train/sessions.jsonl.gz','rt') as f:
        for i,line in enumerate(itertools.islice(f,start+32)):
            if i<start or i in skip: continue
            text=json.loads(line)['text']; ids=r.tokenize(text); ofs=np.array(r.token_offsets(text)); spans=assistant_spans(text); calls=tool_call_spans(text,spans); args=tool_args_spans(text,calls)
            ix=np.flatnonzero(model_output_mask(text,ofs,spans)&model_output_mask(text,ofs,calls)&model_output_mask(text,ofs,args)); ix=ix[ix>0]
            if not len(ix): continue
            sample=np.sort(rng.choice(ix,min(len(ix),16),replace=False)); bits=np.zeros(5); seen=0
            for lo,hi,s,prepend in plan(len(ids),r.context-int(r.bos_id is not None),r.bos_id,ids[0]):
                sub=sample[(sample>=s)&(sample<hi)]
                if not len(sub): continue
                x=([r.bos_id] if prepend else [])+ids[lo:hi]; t=torch.tensor(x); pos=sub-lo+int(prepend)-1; y=np.array(ids[lo:hi])[sub-lo]; raw=r._base_logits(t[None])[0]; pred=raw[pos]
                active=torch.zeros(len(x),dtype=torch.bool)
                for a,b in call_ranges(x,enter,resets): active[a:b]=True
                lp=[(pred*torch.where(active[pos,None],scale,1.)).log_softmax(-1)[torch.arange(len(y)),y] for scale in (.85,1.,1.15)]
                fixed=torch.logsumexp(torch.stack(lp,1)+torch.tensor([.125,.75,.125]).log(),1)
                adaptive=apply_window(raw,t,x,enter,resets)[pos].log_softmax(-1)[torch.arange(len(y)),y]
                bits-=np.array([v.sum().item() for v in (*lp,fixed,adaptive)])/math.log(2); seen+=len(y)
            assert seen==len(sample); rows.append([*(bits*len(ix)/seen),span_bytes(text,args),seen])
    rows=np.array(rows); sums=rows.sum(0); boot=rows[np.random.default_rng(5441).integers(len(rows),size=(2000,len(rows)))].sum(1)
    print('docs',len(rows),'samples',int(sums[-1]),'bytes',int(sums[-2]),'bpb[.85,1,1.15,fixed_mix,adaptive]',(sums[:5]/sums[-2]).tolist())
    for j in [1,2,3]: print('gain vs arm',j,(sums[j]-sums[4])/sums[-2],'CI',np.quantile((boot[:,j]-boot[:,4])/boot[:,-2],[.025,.975]).tolist())


if __name__=='__main__': main(sys.argv[1],sys.argv[2],Path(sys.argv[3]),int(sys.argv[4]))
