"""Compare boundary-aware BPE spelling scans with full decode on packed TRAIN windows."""
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
from tokenizers import Tokenizer

MARKER='<tool_call>'


def build(tok):
    pieces=[tok.id_to_token(i) for i in range(tok.get_vocab_size())]
    assert all(pieces) and all(tok.decode([i],skip_special_tokens=False)==p for i,p in enumerate(pieces) if p.isascii() and '<' in p)
    candidates=np.array(['<' in p for p in pieces])
    def count(ids):
        total=0
        for i in np.flatnonzero(candidates[ids]):
            first=pieces[ids[i]]; end=first.rfind('<')+len(MARKER); text=first
            j=i+1
            while len(text)<end and j<len(ids):
                text+=pieces[ids[j]]; j+=1
            # Ignore matches starting in a later piece, which is itself a candidate.
            total+=text[:len(first)+len(MARKER)-1].count(MARKER)
        return total
    return count


def main(out):
    t=perf_counter(); tok=Tokenizer.from_file('/data/tokenizer/tokenizer.json'); assert json.loads(tok.to_str())['decoder']['type']=='ByteLevel'; count=build(tok); setup=perf_counter()-t
    for s in (MARKER,'z'+MARKER+'\n','é'+MARKER*2+'✅','<<tool_call>','<tool_cal','<|end_of_text|>'+MARKER):
        ids=np.array(tok.encode(s,add_special_tokens=False).ids); assert count(ids)==s.count(MARKER)
    src=np.memmap('/data/train/tokens.bin',mode='r',dtype=np.uint32); n=32768; size=256; rng=np.random.default_rng(617)
    panels=[np.arange(size),rng.choice(np.arange(size,len(src)//n),size,replace=False)]; results=[]
    for order in panels:
        ms=[]; totals=[]
        for j,k in enumerate(order):
            ids=np.array(src[k*n:(k+1)*n]); fns=[count,lambda x:tok.decode(x.tolist(),skip_special_tokens=False).count(MARKER)]; elapsed=[0,0]; hits=[0,0]
            for a in ((0,1) if j%2==0 else (1,0)):
                t=perf_counter(); hits[a]=fns[a](ids); elapsed[a]=(perf_counter()-t)*1000
            assert hits[0]==hits[1],(int(k),hits); totals.append(hits[0]); ms.append(elapsed)
        results.append(dict(windows=len(order),all_counts_exact=True,total_hits=sum(totals),median_ms_scan_decode=np.median(ms,axis=0).tolist()))
    ref=json.loads((Path(__file__).parent/'packed_selection.json').read_text()); assert results[0]['total_hits']==ref['decoded_hits']
    result=dict(window=n,setup_seconds=setup,prefix=results[0],disjoint_random=results[1]); print(result,flush=True)
    with out.open('x') as f: json.dump(result,f,indent=2); f.write('\n')


if __name__=='__main__': main(Path(sys.argv[1]))
