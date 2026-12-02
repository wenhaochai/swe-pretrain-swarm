"""TRAIN-only finite-panel exposure and sampling concentration on native packed windows."""
import gzip
import json
from pathlib import Path
import sys

import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
from crop_exposure import M,Tokenizer,score,decode_offsets


def main(out):
    torch.set_num_threads(1); ds=Path('/data/train'); n=32768; k=256; limit=n*k
    src=np.memmap(ds/'tokens.bin',mode='r',dtype=np.uint32); bounds=np.load(ds/'offsets.npy'); windows=src[:limit].reshape(k,n)
    tok=Tokenizer.from_file('/data/tokenizer/tokenizer.json'); cfg=dict(M.CONFIG,hidden=16,inter=32,layers=1,heads=2,kv_heads=2,head_dim=8); scorer=M._M(M.Qwen3(cfg),tok,torch.device('cpu'),n)
    marker='<tool_call>'; needle=scorer.tokenize(marker); assert needle and scorer.detokenize(needle)==marker
    hit=np.ones((k,n-len(needle)+1),dtype=bool)
    for j,token in enumerate(needle): hit &= windows[:,j:j+hit.shape[1]]==token
    proxy=hit.sum(1); literal=np.array([scorer.detokenize(x.tolist()).count(marker) for x in windows]); mask=np.zeros(limit,dtype=bool)
    with gzip.open(ds/'sessions.jsonl.gz','rt') as f:
        covered=0
        for i,line in enumerate(f):
            lo,hi=map(int,bounds[i]); assert lo==covered
            row=json.loads(line); text=row['text']; ids=scorer.tokenize(text); packed=src[lo:hi]; left=next((a for a,b in ((0,0),(1,1),(0,1),(1,0)) if np.array_equal(ids,packed[a:len(packed)-b])),None); assert left is not None
            off=decode_offsets(scorer,ids,text); a=score.assistant_spans(text); c=score.tool_call_spans(text,a); s=score.tool_args_spans(text,c)
            isarg=np.logical_and.reduce([score.model_output_mask(text,off,v) for v in (a,c,s)]); start=lo+left; count=min(len(ids),max(0,limit-start)); mask[start:start+count]=isarg[:count]
            covered=hi
            if covered>=limit: break
    assert covered>=limit; density=mask.reshape(k,n)[:,1:].mean(1); base=float(density.mean()); idx=np.arange(k)
    def compare(cue):
        winner=np.where(cue[None,:]>cue[:,None],idx[None,:],idx[:,None]); prob=.75/k+.25*np.bincount(winner.ravel(),minlength=k)/k**2
        assert np.isclose(prob.sum(),1); return dict(quarter_mix=float(prob@density),delta=float(prob@density-base),effective_windows=float(1/(prob@prob)))
    result=dict(windows=k,window=n,sessions=i+1,uniform=base,exact_marker_counts=int((proxy==literal).sum()),packed_hits=int(proxy.sum()),decoded_hits=int(literal.sum()),packed_marker=compare(proxy),literal_marker=compare(literal),oracle=compare(density)); assert result['oracle']['delta']>=result['packed_marker']['delta']-1e-12
    with out.open('x') as f: json.dump(result,f,indent=2); f.write('\n')
    print(result,flush=True)


if __name__=='__main__': main(Path(sys.argv[1]))
