"""Replicate the fixed reference window comparison on disjoint fit and score repos."""
import gzip,hashlib,json,shutil,sys
from pathlib import Path
import numpy as np
here=Path(__file__).resolve().parent;sys.path[:0]=[str(here.parent/'dataref-window-transfer'),str(here.parent/'independent-bpe-d64-transfer')];import study as S,selection as P
assert S.sha(Path(S.__file__))=='fe542d90a8a8a8a66a370bd6cc795e9f1b8b4e609d75d9cb3af02c5da892474a'

def prepare(out):
    # Run the parent's provenance gates first without reusing any fitted model.
    out.mkdir();S.prepare(out/'parent-check');root=Path('/data/train');old=S.load(S.panel);offset=P._offsets(root);keys,_=P._scan(set(),root);assert len(keys)==len(offset);blocked=set(keys[:96])|set(old['repo_keys']);seen=set();fit=[]
    for i,k in enumerate(keys):
        if k not in blocked and k not in seen:
            fit.append(i);seen.add(k)
            if len(fit)==96:break
    assert len(seen)==96;P.KEY=b'sr51-dataref-disjoint-window-replication-v1';panel=P.select(keys,fit,list(range(96)),old['ids'],size=48);assert not set(panel['repo_keys'])&(blocked|seen) and not seen&blocked
    d=out/'data'/'train';d.mkdir(parents=True);td=out/'data'/'tokenizer';td.mkdir();(td/'tokenizer.json').symlink_to('/data/tokenizer/tokenizer.json');spans=[];end=0;selected=set(fit);written=[]
    with gzip.open(root/'sessions.jsonl.gz','rb') as inp,gzip.open(d/'sessions.jsonl.gz','xb') as dst:
        for i,line in enumerate(inp):
            if i in selected:
                assert P._repo_key(line)==keys[i];dst.write(line);written.append(i)
            if i==fit[-1]:break
    assert written==fit
    with (root/'tokens.bin').open('rb') as inp,(d/'tokens.bin').open('xb') as dst:
        for i in fit:
            lo,hi=map(int,offset[i]);n=hi-lo;assert n>0;inp.seek(lo*4);chunk=inp.read(n*4);assert len(chunk)==n*4;dst.write(chunk);spans.append((end,end+n));end+=n
    np.save(d/'offsets.npy',np.asarray(spans,dtype=offset.dtype));assert (d/'tokens.bin').stat().st_size==end*4;S.save(out/'panel.json',panel);S.save(out/'provenance.json',dict(fit=fit,tokens=end,files={p.name:S.sha(p) for p in d.iterdir()}));print('prepared disjoint fit and score panels:',len(fit),len(panel['ids']),flush=True)

if __name__=='__main__':
    cmd=sys.argv[1];out=Path(sys.argv[2]).resolve()
    if cmd=='prepare':prepare(out)
    elif cmd=='fit':
        s=int(sys.argv[3]);arm=sys.argv[4];assert s in S.seeds and arm in S.arms;S.data=out/'data';assert all(S.sha(S.data/'train'/n)==h for n,h in S.load(out/'provenance.json')['files'].items());S.fit(out,s,arm)
    elif cmd=='pair':
        s=int(sys.argv[3]);assert s in S.seeds;S.pair(out,s)
    elif cmd=='report':S.report(out)
    else:raise ValueError(cmd)
