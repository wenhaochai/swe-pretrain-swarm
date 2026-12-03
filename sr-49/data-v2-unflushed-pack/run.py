"""Compare emitted argument targets at fixed T32K window quotas, no final flush."""
import contextlib
import importlib.util
import json
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('packing',HERE.parent/'data-v2-short-pack/run.py');p=importlib.util.module_from_spec(spec);spec.loader.exec_module(p);t=p.t
T=32768;QUOTA=96

def measure(d,cap):
    windows,emitted=p.groups(d,T,cap);assert emitted>=QUOTA
    # Find the first input prefix that produces this many windows, including any pending input.
    lo,hi=1,len(d)
    while lo<hi:
        mid=(lo+hi)//2
        if p.groups(d[:mid],T,cap)[1]>=QUOTA:hi=mid
        else:lo=mid+1
    found,n=p.groups(d[:lo],T,cap);assert n>=QUOTA and found[:QUOTA]==windows[:QUOTA] and p.groups(d[:lo-1],T,cap)[1]<QUOTA
    def count(part):return sum(d[i][1] for g in part for i in g)
    return dict(args=count(windows[:QUOTA]),last48_args=count(windows[QUOTA//2:QUOTA]),input_docs=lo,emitted_docs=sum(map(len,windows[:QUOTA])),all_emitted=emitted,all_emitted_args=count(windows[:emitted]))

def main():
    root='/data/train';info=t.ES.auto_discover_subsets(root);ids,off=t.load_source_tokens(root);dec=t.SourceDecoder('/data/tokenizer/tokenizer.json')
    with contextlib.redirect_stdout(sys.stderr):tok=t.fit_copy_tokenizer(ids,off,dec,target_vocab=32768,fit_docs=2800,seed=0,max_mb=48,extra_gz_paths=list(info['paths'].values()))
    tag=t.ToolArgsTokenTagger(tok);old=json.loads((p.HERE/'results.json').read_text());rows=[]
    for r,w in ((0,0),(0,1),(1,0),(1,1)):
        d=p.documents(info,tok,tag,r,w,160,(T,))[T];ref=next(x for x in old['rows'] if (x['rank'],x['worker'],x['T'])==(r,w,T));assert len(d)==160 and ref['docs']==64
        arms={}
        for name,cap in (('stock',1),('two',2)):
            assert p.layouts(d[:64],T,cap)==ref[name];arms[name]=measure(d,cap)
        rows.append(dict(rank=r,worker=w,**arms))
    sums={k:{f:sum(x[k][f] for x in rows) for f in rows[0][k]} for k in ('stock','two')};gain=sums['two']['args']/sums['stock']['args']-1;wins=sum(x['two']['args']>x['stock']['args'] for x in rows)
    print(json.dumps(dict(rows=rows,quota=QUOTA,sums=sums,relative_gain=gain,wins=wins,gate=gain>=.05 and wins>=3,scope='Fixed emitted window quotas per worker, no final flush. TRAIN-only simulated layouts; not identical input at cutoff, live queue, GPU speed or BPB. Last 48 are a suffix of the 96, not independent.'),indent=2))

if __name__=='__main__':main()
