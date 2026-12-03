"""TRAIN document-draw diagnostic only; no fitted weights used in a recipe."""
from collections import Counter
import importlib.util
import itertools
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('density',HERE.parent/'data-extra-byte-density/run.py')
d=importlib.util.module_from_spec(spec);spec.loader.exec_module(d)


def collect(info,sub,path,start):
    blocks=[Counter() for _ in range(3)];counts=[0]*3;seen=0
    for i,raw in enumerate(itertools.islice(d.es._open_gz_lines(str(path)),start,start+768)):
        seen+=1;j=i//256
        if not d.es._fast_accept_raw_line(raw,info['require_res1'],info['require_think'],info['require_tool_call']):continue
        obj=json.loads(raw);text=obj['text']
        if (info['require_res1'] and obj.get('resolved') not in (1,True)) or len(text)<256:continue
        if sub in info['strip_stub']:text=d.es._strip_trailing_empty_args_turn(text)
        if (info['require_think'] and '<think>' not in text) or (info['require_tool_call'] and '<tool_call>' not in text):continue
        counts[j]+=1
        for a,b in d.tool_call_spans(text,d.assistant_spans(text)):
            spans=d.tool_args_spans(text,[(a,b)])
            if not spans:continue
            m=d.es._TOOL_NAME_RE.match(text,a,b);assert m and len(spans)==1
            u,v=spans[0];blocks[j][m[1]]+=len(text[u:v].encode())
    assert seen==768 and min(counts)>0
    return counts,blocks


def main():
    info=d.es.auto_discover_subsets(str(d.ROOT));default=dict(info['weights']);names=list(default)
    panels={s:collect(info,s,p,96) for s,p in info['paths'].items()};native=collect(info,None,d.ROOT/'sessions.jsonl.gz',192)
    def score(w,j):
        mix=Counter();target=native[1][j]
        for s,weight in zip(names,w):
            counts,blocks=panels[s]
            for tool,n in blocks[j].items():mix[tool]+=weight*n/counts[j]
        total=mix.total();nt=target.total();return .5*sum(abs(mix[k]/total-target[k]/nt) for k in sorted(mix.keys()|target.keys()))
    ref=tuple(default.values());best=min(itertools.product(range(1,5),repeat=len(names)),key=lambda w:(score(w,0),sum(abs(x-y) for x,y in zip(w,ref)),w))
    rows=[dict(default_tv=score(ref,j),fit_tv=score(best,j),delta_tv=score(best,j)-score(ref,j)) for j in range(3)]
    prior=json.loads((HERE.parent/'data-extra-byte-density/results.json').read_text())['groups']
    for s,(counts,blocks) in {**panels,'native_eligible':native}.items():assert counts[0]==prior[s]['sessions'] and blocks[0].total()==prior[s]['argument_bytes']
    print(json.dumps(dict(default=default,fitted=dict(zip(names,best)),panels=rows,eligible_docs={s:v[0] for s,v in {**panels,'native_eligible':native}.items()},both_held_improved=all(r['delta_tv']<0 for r in rows[1:]),scope='First block fit only. Held blocks disjoint file rows, not independent repositories. Ideal weighted document draws, not delivered windows, BPB or GPU evidence.'),indent=2))

if __name__=='__main__':main()
