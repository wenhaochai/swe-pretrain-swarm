"""python -I bench.py PARENT_RECIPE TRAIN_ONLY_CHECKPOINT /data"""
import gzip
import importlib.util
import itertools
import json
from pathlib import Path
import statistics
import sys
import time

import numpy as np
import torch

here = Path(__file__).resolve().parent
sys.path[:0]=[str(here/'recipe'),'/task']
import model as alt
from nanotb.appl import decode_offsets
from nanotb.bpb import plan, _bits_of
from nanotb.score import assistant_spans, tool_call_spans, tool_args_spans, model_output_mask


def prepare(m,text):
    ids=list(m.tokenize(text)); assert m.detokenize(ids)==text
    a=assistant_spans(text);tc=tool_call_spans(text,a);args=tool_args_spans(text,tc)
    off=decode_offsets(m,ids,text); assert off is not None
    masks=[model_output_mask(text,off,sp) for sp in (a,tc,args)]
    return np.asarray(ids),off,masks[0],masks[0]&masks[1],masks[0]&masks[1]&masks[2]


def main(parent,ckpt,root):
    torch.set_num_threads(1); spec=importlib.util.spec_from_file_location('old_model',parent/'model.py')
    base=importlib.util.module_from_spec(spec);sys.modules['old_model']=base;spec.loader.exec_module(base)
    device=torch.device('cpu'); models=[lib.load(ckpt,device) for lib in (base,alt)]
    assert all(m.pointer is None and not m.dyn_cfg.get('enabled') for m in models)
    tok=models[0].tok
    for piece in (b'', b'\x00', b'\xf0\x9f\x98\x80', b'\xef\xbf\xbd', b'\xe2\x82', b'\xc3('):
        seq=[tok.mergeable_ranks[bytes([byte])] for byte in piece]
        for m in models:
            for typ in (list,tuple,iter,np.asarray):
                assert m.detokenize(typ(seq))==piece.decode('utf-8',errors='replace')
    rng=np.random.default_rng(5461)
    for seq in [[i] for i in range(tok.vocab_size)]+[rng.integers(0,tok.vocab_size,rng.integers(0,17)).tolist() for _ in range(1024)]:
        expect=models[0].detokenize(seq)
        for typ in (list,tuple,iter,np.asarray):assert models[1].detokenize(typ(seq))==expect
    with gzip.open(root/'train/sessions.jsonl.gz','rt') as f:
        texts=[json.loads(s)['text'] for s in itertools.islice(f,96,104)]
    saved=[prepare(models[0],s) for s in texts]
    timing=[[],[]]
    for k in range(6):
        for j in (k%2,1-k%2):
            elapsed=0
            for s,expected in zip(texts,saved):
                t=time.perf_counter(); res=prepare(models[j],s);elapsed+=time.perf_counter()-t
                assert all(np.array_equal(v,w) for v,w in zip(expected,res))
            timing[j].append(elapsed)
    # Fresh model instances for scoring, as in the judge. Compare the first four
    # argument-bearing judge windows/session and bit totals at every argument row there.
    del models
    models=[lib.load(ckpt,device) for lib in (base,alt)]
    bits=0.; targets=windows=0
    with torch.no_grad():
        for ids,_,_,_,mask in saved:
            count=0; m=models[0]; L=m.context-int(m.bos_id is not None)
            for lo,hi,s,add in plan(len(ids),L,m.bos_id,ids[0]):
                ix=np.flatnonzero(mask[s:hi])+s; ix=ix[ix>0]
                if not len(ix):continue
                x=torch.tensor(np.r_[m.bos_id,ids[lo:hi]] if add else ids[lo:hi]).unsqueeze(0)
                u,v=[m.logits(x) for m in models]; assert torch.equal(u,v) and torch.isfinite(u).all()
                r=ix-lo+int(add)-1; ans=torch.tensor(ids[ix]); b,c=[_bits_of(z[0,r],ans) for z in (u,v)]
                assert np.array_equal(b,c); bits+=b.sum(dtype=np.float64).item(); targets+=len(ix);windows+=1;count+=1
                if count>=4:break
    assert targets>0
    print('sessions/tokens/arg tokens',len(texts),sum(len(r[0]) for r in saved),sum(r[-1].sum() for r in saved))
    print('preparation seconds',timing,'median',list(map(statistics.median,timing)),'median paired ratio',statistics.median(x/y for x,y in zip(*timing)))
    print('identical logits/bit values on',windows,'windows',targets,'argument targets',bits,'bits')


if __name__=='__main__':main(*map(Path,sys.argv[1:]))
