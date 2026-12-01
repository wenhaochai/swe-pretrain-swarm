"""All-target paired confidence controls; reduced CPU checkpoint, train text only.
python -I exact_static.py TOOL_PRIOR_RECIPE CHECKPOINT /data START COUNT
No frequency prior: every arm starts with the same post-pointer logits.
"""
import gzip
import itertools
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch


def main(src, checkpoint, root, start, count):
    sys.path[:0] = [src, str(Path(__file__).resolve().parent/'recipe'), '/task']
    import model
    from confidence import call_ranges, apply_window
    from nanotb.bpb import plan
    from nanotb.score import assistant_spans, tool_call_spans, tool_args_spans, model_output_mask, span_bytes
    torch.set_num_threads(2); r = model.load(checkpoint,torch.device('cpu'))
    enter = r.tok.token_to_id('<tool_call>'); resets = {r.tok.token_to_id('</tool_call>'),r.eot_id,r.eos_id}
    records = []
    with gzip.open(root/'train/sessions.jsonl.gz','rt') as f:
        for i,line in enumerate(itertools.islice(f,start,start+count)):
            text = json.loads(line)['text']; ids = np.array(r.tokenize(text)); off = np.array(r.token_offsets(text))
            spans = assistant_spans(text); calls = tool_call_spans(text,spans); args = tool_args_spans(text,calls)
            mask = np.logical_and.reduce([model_output_mask(text,off,s) for s in (spans,calls,args)])
            seen = active = 0; gains = np.zeros(4)
            for lo,hi,s,prep in plan(len(ids),r.context-int(r.bos_id is not None),r.bos_id,ids[0]):
                ix = np.flatnonzero(mask[s:hi])+s; ix = ix[ix>0]; seen += len(ix)
                if not len(ix): continue
                x = np.r_[r.bos_id,ids[lo:hi]] if prep else ids[lo:hi]; tokens = x.tolist(); inside = np.zeros(len(x),bool)
                for a,b in call_ranges(tokens,enter,resets): inside[a:b] = True
                pos = ix-lo+int(prep)-1; keep = inside[pos]; pos = pos[keep]; active += len(pos)
                if not len(pos): continue
                t = torch.from_numpy(x); y = ids[ix[keep]]; raw = r._base_logits(t[None])[0]; rows = raw[pos]; index = torch.arange(len(pos))
                base = rows.log_softmax(-1)[index,y]; sharp = (1.15*rows).log_softmax(-1)[index,y]
                soft = (.85*rows).log_softmax(-1)[index,y]
                fixed = torch.logsumexp(torch.stack([soft,base,sharp],1)+torch.tensor([.125,.75,.125]).log(),1)
                mix = apply_window(raw,t,tokens,enter,resets)[pos].log_softmax(-1)[index,y]
                gains += np.array([(mix-arm).double().sum().item() for arm in (base,sharp,fixed,soft)])/math.log(2)
            assert seen == int(mask[1:].sum())
            records.append([*gains,span_bytes(text,args),seen,active])
            if (i+1)%32==0 or i+1==count:
                v = np.array(records); sm = v.sum(0); boot = v[np.random.default_rng(5441).integers(len(v),size=(2000,len(v)))].sum(1)
                print('end',start+i,'docs',len(v),'bytes,targets,active',sm[4:].astype(int).tolist(),'adaptive gain vs base,sharp,fixed,soft',(sm[:4]/sm[4]).tolist(),'session_CI',np.quantile(boot[:,:4]/boot[:,4:5],[.025,.975],axis=0).T.tolist(),flush=True); records=[]


if __name__=='__main__': main(sys.argv[1],sys.argv[2],Path(sys.argv[3]),int(sys.argv[4]),int(sys.argv[5]))
