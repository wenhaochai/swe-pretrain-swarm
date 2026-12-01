"""Exact paired reduction on the two reduced-model horizon blocks; no GPU recipe changes.
Usage: python -I exact_gain.py CHECKPOINT /data 512 64
"""
import gzip
import itertools
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

sys.path[:0] = [str(Path(__file__).resolve().parent/'recipe'), '/task']
import model
from nanotb.bpb import plan
from nanotb.score import assistant_spans, tool_call_spans, tool_args_spans, model_output_mask, span_bytes
from tool_prior import runs


def main(checkpoint, root, start, count):
    torch.set_num_threads(2)
    r = model.load(checkpoint, torch.device('cpu')); records = []
    keys = sorted(r.tool_prior); parts = []
    with gzip.open(root/'train/sessions.jsonl.gz', 'rt') as f:
        for i,line in enumerate(itertools.islice(f,start,start+count)):
            text = json.loads(line)['text']; ids = np.asarray(r.tokenize(text)); off = np.array(r.token_offsets(text))
            spans = assistant_spans(text); calls = tool_call_spans(text,spans); args = tool_args_spans(text,calls)
            mask = np.logical_and.reduce([model_output_mask(text,off,s) for s in (spans,calls,args)])
            n = 0; gain = 0.; visited = 0; by_key = np.zeros((len(keys),2))
            for lo,hi,s,prep in plan(len(ids),r.context-int(r.bos_id is not None),r.bos_id,ids[0]):
                ix = np.flatnonzero(mask[s:hi])+s; ix = ix[ix>0]; visited += len(ix)
                if not len(ix): continue
                x = np.r_[r.bos_id,ids[lo:hi]] if prep else ids[lo:hi]; pos = ix-lo+int(prep)-1; raw = None
                for a,b,key in runs(x,r.tok):
                    active = (pos>=a)&(pos<b)
                    if key not in r.tool_prior or not active.any(): continue
                    if raw is None: raw = r._base_logits(torch.from_numpy(x)[None])[0]
                    row = raw[pos[active]]; shift = r.tool_prior[key]; y = ids[ix[active]]
                    z = (row+shift).log_softmax(-1)-row.log_softmax(-1)
                    delta = z[torch.arange(len(y)),y].double().sum().item()/math.log(2)
                    gain += delta; n += len(y); by_key[keys.index(key)] += (delta,len(y))
            assert visited == int(mask[1:].sum())
            parts.append(by_key); records.append((gain,span_bytes(text,args),visited,n))
            if (i+1)%32==0 or i+1==count:
                v = np.array(records); sm = v.sum(0); sel = np.random.default_rng(5426).integers(len(v),size=(2000,len(v))); boot = v[sel].sum(1)
                k = np.array(parts); kt = k.sum(0); assert np.allclose(kt.sum(0),sm[[0,3]])
                for j,key in enumerate(keys):
                    ci = np.quantile(k[sel,j,0].sum(1)/boot[:,1],[.025,.975])
                    print(key,'active_targets',int(kt[j,1]),'gain_per_total_arg_byte',kt[j,0]/sm[1],'CI',ci.tolist())
                parts=[]
                print('through',start+i,'docs',len(v),'targets,active',sm[2:].astype(int).tolist(),'bytes',int(sm[1]),'exact_gain',sm[0]/sm[1],'session_CI',np.quantile(boot[:,0]/boot[:,1],[.025,.975]).tolist(),flush=True); records=[]


if __name__=='__main__': main(sys.argv[1],Path(sys.argv[2]),int(sys.argv[3]),int(sys.argv[4]))
