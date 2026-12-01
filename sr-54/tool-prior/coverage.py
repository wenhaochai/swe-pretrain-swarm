"""Count actual proposal work and coverage on train sessions; no model forwards.
python -I coverage.py /path/to/smoke/checkpoint /data 576
"""
import gzip
import itertools
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
sys.path[:0] = [str(Path(__file__).resolve().parent/'recipe'),'/task']
import model
from tool_prior import runs
from nanotb.bpb import plan
from nanotb.score import assistant_spans, tool_call_spans, tool_args_spans, model_output_mask


def main(checkpoint,root,start):
    m = model.load(checkpoint,torch.device('cpu')); table = m.tool_prior
    for_context = {w:np.zeros(6) for w in (256,32768)}
    with gzip.open(root/'train/sessions.jsonl.gz','rt') as f:
        for i,line in enumerate(itertools.islice(f,start+32)):
            if i<start: continue
            text = json.loads(line)['text']; ids = np.asarray(m.tokenize(text)); off = np.asarray(m.token_offsets(text))
            spans = assistant_spans(text); calls = tool_call_spans(text,spans); args = tool_args_spans(text,calls)
            mask = model_output_mask(text,off,spans)&model_output_mask(text,off,calls)&model_output_mask(text,off,args)
            for w,stats in for_context.items():
                for lo,hi,s,prep in plan(len(ids),w-int(m.bos_id is not None),m.bos_id,ids[0]):
                    x = np.r_[m.bos_id,ids[lo:hi]] if prep else ids[lo:hi]; off0 = int(prep); s = max(s,lo+1-off0)
                    row = np.zeros(len(x),bool); a = s-lo+off0-1; row[a:a+hi-s] = mask[s:hi]
                    t0 = time.perf_counter(); found = [(p,q) for p,q,key in runs(x,m.tok) if key in table]; dt = time.perf_counter()-t0
                    stats += [row.sum(),sum(row[p:q].sum() for p,q in found),len(x),sum(q-p for p,q in found),len(found),dt]
    for w,(t,c,n,r,k,dt) in for_context.items():
        print(f'context={w} scored_arg_tokens={t:.0f} corrected={c:.0f} all_forward_rows={n:.0f} corrected_rows={r:.0f} range_adds={k:.0f} host_scan_s={dt:.3f}')


if __name__=='__main__': main(sys.argv[1],Path(sys.argv[2]),int(sys.argv[3]))
