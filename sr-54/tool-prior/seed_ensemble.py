"""CPU-only diversity test: arithmetic vs geometric pooling of independently trained trunks.
python -I seed_ensemble.py FIRST SECOND /data START COUNT [DOUBLE_STEP_SINGLE] [--no-pointer] [--probe-windows]
Same reduced tokenizer required. No lexical prior or confidence mixing on any arm.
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


def main(first, second, root, start, count, single=None, no_pointer=False, probe_windows=False):
    assert (first/'custom_tok.json').read_bytes() == (second/'custom_tok.json').read_bytes()
    torch.set_num_threads(2); a,b = [model.load(p,torch.device('cpu')) for p in (first,second)]
    assert a.context==b.context and a.bos_id==b.bos_id
    c = None
    if single is not None:
        assert (single/'custom_tok.json').read_bytes() == (first/'custom_tok.json').read_bytes()
        c = model.load(single,torch.device('cpu')); assert c.context==a.context and c.bos_id==a.bos_id
    if no_pointer:
        for r in (a,b,c):
            if r is not None:
                assert r.pointer is not None
                r.pointer = None
    width = 5 if c is not None else 4
    records=[]
    with gzip.open(root/'train/sessions.jsonl.gz','rt') as f:
        for line in itertools.islice(f,start,start+count):
            text=json.loads(line)['text']; ids=np.array(a.tokenize(text)); off=np.array(a.token_offsets(text))
            spans=assistant_spans(text); calls=tool_call_spans(text,spans); args=tool_args_spans(text,calls)
            mask=np.logical_and.reduce([model_output_mask(text,off,s) for s in (spans,calls,args)])
            seen=0; bits=np.zeros(width)
            bos = None if probe_windows else a.bos_id
            for lo,hi,s,prep in plan(len(ids),a.context-int(bos is not None),bos,ids[0]):
                ix=np.flatnonzero(mask[s:hi])+s; ix=ix[ix>0]; seen+=len(ix)
                if not len(ix): continue
                pos=ix-lo+int(prep)-1; x=torch.from_numpy(np.r_[a.bos_id,ids[lo:hi]] if prep else ids[lo:hi])[None]; index=torch.arange(len(ix)); y=ids[ix]
                u,v=[r._base_logits(x)[0,pos] for r in (a,b)]
                p,q=[z.log_softmax(-1)[index,y] for z in (u,v)]
                arith=torch.logaddexp(p,q)-math.log(2); geom=((u+v)*.5).log_softmax(-1)[index,y]
                arms = [p,q,arith,geom]
                if c is not None: arms.append(c._base_logits(x)[0,pos].log_softmax(-1)[index,y])
                bits -= np.array([z.double().sum().item() for z in arms])/math.log(2)
            assert seen==mask[1:].sum(); records.append([*bits,span_bytes(text,args),seen])
    rows=np.array(records); total=rows.sum(0); boot=rows[np.random.default_rng(5481).integers(len(rows),size=(2000,len(rows)))].sum(1)
    print('docs',len(rows),'bytes,targets',total[-2:].astype(int).tolist(),'BPB first,second,arith,geom'+(',single' if c is not None else ''),(total[:width]/total[width]).tolist())
    for i,j in [(0,1),(0,2),(1,2),(2,3)]+([(4,2),(4,3)] if c is not None else []):
        print('gain',i,'minus',j,(total[i]-total[j])/total[width],np.quantile((boot[:,i]-boot[:,j])/boot[:,width],[.025,.975]).tolist())


if __name__=='__main__':
    tail = sys.argv[6:]; no_pointer = '--no-pointer' in tail
    if no_pointer: tail.remove('--no-pointer')
    probe_windows = '--probe-windows' in tail
    if probe_windows: tail.remove('--probe-windows')
    main(*map(Path,sys.argv[1:4]),*map(int,sys.argv[4:6]),*map(Path,tail),no_pointer=no_pointer,probe_windows=probe_windows)
