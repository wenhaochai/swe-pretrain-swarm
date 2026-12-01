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


def reduced_arms(raw, t, pos, ranges):
    # Compute only the observed-token marginal. Earlier tokens in a call, including
    # unscored header tokens, update weights; the current observation never does.
    values = [torch.empty(len(pos),dtype=torch.float64) for _ in range(3)]
    for a,b in ranges:
        use = (pos>=a)&(pos<b); b = min(b,len(t)-1)
        if not use.any(): continue
        rows = raw[a:b]; y = t[a+1:b+1,None]
        lp = torch.stack([(rows*s).log_softmax(-1).gather(1,y)[:,0] for s in (.85,1.,1.15)],1).double()
        past = torch.cat([torch.zeros_like(lp[:1]),lp.cumsum(0)[:-1]])
        for out,cols,prior in zip(values,([0,1,2],[1,2],[0,1]),([.125,.75,.125],[.75,.125],[.125,.75])):
            logw = (past[:,cols]+torch.tensor(prior,dtype=torch.float64).log()).log_softmax(1)
            out[use] = (logw+lp[:,cols]).logsumexp(1)[pos[use]-a]
    return values


def main(src, checkpoint, root, start, count, ablate=False, beta=None, factorial=False):
    sys.path[:0] = [src, str(Path(__file__).resolve().parent/'recipe'), '/task']
    import model
    from confidence import call_ranges, apply_window
    from nanotb.bpb import plan
    from nanotb.score import assistant_spans, tool_call_spans, tool_args_spans, model_output_mask, span_bytes
    torch.set_num_threads(2); r = model.load(checkpoint,torch.device('cpu'))
    enter = r.tok.token_to_id('<tool_call>'); resets = {r.tok.token_to_id('</tool_call>'),r.eot_id,r.eos_id}
    assert sum((ablate,beta is not None,factorial)) <= 1
    if factorial: from tool_prior import apply as apply_prior
    width = 5 if factorial else 1 if beta is not None else 2 if ablate else 4
    records = []
    with gzip.open(root/'train/sessions.jsonl.gz','rt') as f:
        for i,line in enumerate(itertools.islice(f,start,start+count)):
            text = json.loads(line)['text']; ids = np.array(r.tokenize(text)); off = np.array(r.token_offsets(text))
            spans = assistant_spans(text); calls = tool_call_spans(text,spans); args = tool_args_spans(text,calls)
            mask = np.logical_and.reduce([model_output_mask(text,off,s) for s in (spans,calls,args)])
            seen = active = 0; gains = np.zeros(width)
            for lo,hi,s,prep in plan(len(ids),r.context-int(r.bos_id is not None),r.bos_id,ids[0]):
                ix = np.flatnonzero(mask[s:hi])+s; ix = ix[ix>0]; seen += len(ix)
                if not len(ix): continue
                x = np.r_[r.bos_id,ids[lo:hi]] if prep else ids[lo:hi]; tokens = x.tolist(); inside = np.zeros(len(x),bool)
                for a,b in call_ranges(tokens,enter,resets): inside[a:b] = True
                pos = ix-lo+int(prep)-1; keep = inside[pos]; pos = pos[keep]; active += len(pos)
                if not len(pos): continue
                t = torch.from_numpy(x); y = ids[ix[keep]]; raw = r._base_logits(t[None])[0]; rows = raw[pos]; index = torch.arange(len(pos))
                if factorial:
                    shifted = apply_prior(raw.clone()[None],t[None],r.tok,r.tool_prior)[0]
                    def score(z): return z[pos].log_softmax(-1)[index,y]
                    def adapt(z): return apply_window(z,t,tokens,enter,resets)
                    plain,prior = score(raw),score(shifted)
                    mix,both = score(adapt(raw)),score(adapt(shifted))
                    terms = (prior-plain,mix-plain,both-plain,both-prior,both-mix)
                    gains += np.array([v.double().sum().item() for v in terms])/math.log(2)
                    continue
                base = rows.log_softmax(-1)[index,y]; sharp = (1.15*rows).log_softmax(-1)[index,y]
                soft = (.85*rows).log_softmax(-1)[index,y]
                fixed = torch.logsumexp(torch.stack([soft,base,sharp],1)+torch.tensor([.125,.75,.125]).log(),1)
                if ablate: full,no_soft,no_sharp = reduced_arms(raw,t,pos,call_ranges(tokens,enter,resets))
                mix = apply_window(raw,t,tokens,enter,resets)[pos].log_softmax(-1)[index,y]
                if ablate: torch.testing.assert_close(full,mix.double(),rtol=0,atol=2e-5)
                arms = (((beta*rows).log_softmax(-1)[index,y],) if beta is not None else
                        (no_soft,no_sharp) if ablate else (base,sharp,fixed,soft))
                gains += np.array([(mix-arm).double().sum().item() for arm in arms])/math.log(2)
            assert seen == int(mask[1:].sum())
            records.append([*gains,span_bytes(text,args),seen,active])
            if (i+1)%32==0 or i+1==count:
                v = np.array(records); sm = v.sum(0); boot = v[np.random.default_rng(5441).integers(len(v),size=(2000,len(v)))].sum(1)
                print('end',start+i,'docs',len(v),'bytes,targets,active',sm[width:].astype(int).tolist(),('prior-base,mix-base,both-base,both-prior,both-mix (bits saved)' if factorial else f'adaptive gain vs fixed {beta}' if beta is not None else 'full gain vs no_soft,no_sharp' if ablate else 'adaptive gain vs base,sharp,fixed,soft'),(sm[:width]/sm[width]).tolist(),'session_CI',np.quantile(boot[:,:width]/boot[:,width:width+1],[.025,.975],axis=0).T.tolist(),flush=True); records=[]


if __name__=='__main__': main(sys.argv[1],sys.argv[2],Path(sys.argv[3]),int(sys.argv[4]),int(sys.argv[5]),'--ablate' in sys.argv[6:], next((float(v.split('=',1)[1]) for v in sys.argv[6:] if v.startswith('--beta=')),None),'--factorial' in sys.argv[6:])
