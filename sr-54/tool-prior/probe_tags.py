"""Compare internal EMA probe targets with judge argument spans on identical train sessions.
python -I probe_tags.py RAW EMA /data START COUNT; no pointer, no fitted corrections.
"""
import gzip
import itertools
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

sys.path[:0]=[str(Path(__file__).resolve().parent/'recipe'),'/task']
import model
from train import ToolArgsTokenTagger
from nanotb.bpb import plan
from nanotb.score import assistant_spans, tool_call_spans, tool_args_spans, model_output_mask, span_bytes


def main(first,second,root,start,count,picks=None):
    assert (first/'custom_tok.json').read_bytes()==(second/'custom_tok.json').read_bytes()
    torch.set_num_threads(2); a,b=[model.load(p,torch.device('cpu')) for p in (first,second)]
    assert a.bos_id is None and b.bos_id is None and a.context==b.context
    a.pointer=b.pointer=None; tagger=ToolArgsTokenTagger(a.tok); stats=np.zeros((3,3)); den=np.zeros(2)
    with gzip.open(root/'train/sessions.jsonl.gz','rt') as f:
        for i,line in enumerate(itertools.islice(f,max(picks)+1 if picks else start+count)):
            if (i not in picks if picks else i<start): continue
            text=json.loads(line)['text']; ids=np.asarray(a.tokenize(text)); off=np.asarray(a.token_offsets(text))
            spans=assistant_spans(text); calls=tool_call_spans(text,spans); args=tool_args_spans(text,calls)
            judge=np.logical_and.reduce([model_output_mask(text,off,s) for s in (spans,calls,args)])
            tags=tagger.tag_session_slice(ids,0,len(ids)); probe=(tags==6)|(tags==7); judge[0]=probe[0]=False
            den += [span_bytes(text,args),a.tok.pb_lens[ids[probe]].sum()]; groups=np.where(judge, np.where(probe,0,1),np.where(probe,2,-1))
            for lo,hi,s,_ in plan(len(ids),a.context,None,ids[0]):
                ix=np.flatnonzero(groups[s:hi]>=0)+s
                if not len(ix): continue
                pos=ix-lo-1; x=torch.from_numpy(ids[lo:hi])[None]; y=ids[ix]; index=torch.arange(len(ix))
                bits=[-r._base_logits(x)[0,pos].log_softmax(-1)[index,y].double().numpy()/math.log(2) for r in (a,b)]
                for j in range(3):
                    g=groups[ix]==j; stats[j]+=[g.sum(),bits[0][g].sum(),bits[1][g].sum()]
    print('targets common,judge-only,tag-only',stats[:,0].astype(int).tolist(),'bytes judge,tag',den.astype(int).tolist())
    for label,rows,d in [('judge',[0,1],den[0]),('tags',[0,2],den[1])]:
        v=stats[rows,1:].sum(0)/d; print(label,'raw,EMA',v.tolist(),'gain',v[0]-v[1])


if __name__=='__main__': main(*map(Path,sys.argv[1:4]),*map(int,sys.argv[4:6]),set(map(int,sys.argv[6:])) or None)
