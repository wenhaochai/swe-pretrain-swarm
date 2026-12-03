"""Does a faster exact tagger reduce elapsed time of the complete serial producer?"""
import contextlib
import importlib.util
import json
from pathlib import Path
import sys
import numpy as np

HERE=Path(__file__).resolve().parent

def load(name,folder):
    spec=importlib.util.spec_from_file_location(name,HERE.parent/folder/'run.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m

p=load('stage','data-v2-stream-profile');g=load('piece','data-v2-tagger-piece-gather');t=p.t

def main():
    root='/data/train';info=t.ES.auto_discover_subsets(root);ids,off=t.load_source_tokens(root);dec=t.SourceDecoder('/data/tokenizer/tokenizer.json')
    with contextlib.redirect_stdout(sys.stderr):tok=t.fit_copy_tokenizer(ids,off,dec,target_vocab=32768,fit_docs=2800,seed=0,max_mb=48,extra_gz_paths=list(info['paths'].values()))
    tag=t.ToolArgsTokenTagger(tok);stock=tag.tag_session_slice;fast,setup=g.gather(tag);old=json.loads((p.HERE/'results.json').read_text())['rows'];rows=[];baseline={}
    for i,name in enumerate(('stock','gather','gather','stock')):
        tag.tag_session_slice=stock if name=='stock' else fast;workers=[]
        for w in ((0,1) if i<2 else (1,0)):
            ref=next(r for r in old if r['worker']==w);windows,row=p.profile(info,tok,tag,w,ref);workers.append(row)
            if i==0:baseline[w]=windows
            else:assert all(np.array_equal(x,y) for a,b in zip(windows,baseline[w],strict=True) for x,y in zip(a,b,strict=True))
        rows.append(dict(mode=name,workers=workers,producer_s=sum(r['total_s'] for r in workers),tag_s=sum(r['stage_s']['tag'] for r in workers)))
    ratios=[rows[a]['producer_s']/rows[b]['producer_s'] for a,b in ((1,0),(2,3))];print(json.dumps(dict(rows=rows,ratios=ratios,table_setup_s=setup,gate=max(ratios)<1,scope='First 16 windows per rank-zero worker at T32768. Sum of two isolated worker elapsed times, not concurrent rank throughput, queue behavior, GPU speed or BPB. Validation, tokenizer fit and table setup outside timer.'),indent=2))

if __name__=='__main__':main()
