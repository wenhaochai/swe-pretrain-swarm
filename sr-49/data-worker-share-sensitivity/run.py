"""Sensitivity of a frozen document-level tool mixture to unequal feeder rates."""
from collections import Counter
import importlib.util
import itertools
import json
import math
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

HERE=Path(__file__).resolve().parent
OLD=HERE.parent/'data-tool-mix-transfer'
spec=importlib.util.spec_from_file_location('transfer',OLD/'run.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
es=m.d.es


def schedules(info,weights):
    # Capture real start() worker assignments without starting reader threads.
    stream=es.ExtraWindowStream(str(m.d.ROOT),SimpleNamespace(bos_id=0,eos_id=1),None,rank=0,world=8,n_workers=2,discovered_info={**info,'weights':[(s,weights[s]) for s,_ in info['weights']]})
    seen={}
    def capture(*,args,**kwargs):
        i,sched=args;seen[i]=sched;return SimpleNamespace(start=lambda:None)
    with patch.object(es.threading,'Thread',capture):assert stream.start()
    assert set(seen)=={0,1} and not set(seen[0])&set(seen[1]);return seen


def main():
    old=json.loads((OLD/'results.json').read_text());info=es.auto_discover_subsets(str(m.d.ROOT));assert dict(info['weights'])==old['default']
    schedules_by_arm={k:schedules(info,old[k]) for k in ('default','fitted')};panels={s:m.collect(info,s,path,96) for s,path in info['paths'].items()};_,native=m.collect(info,None,m.d.ROOT/'sessions.jsonl.gz',192)
    def score(sched,j,q):
        mix=Counter();target=native[j]
        for i,prob in enumerate((q,1-q)):
            for src in sched[i]:
                counts,blocks=panels[src]
                for tool,n in blocks[j].items():mix[tool]+=prob*n/(len(sched[i])*counts[j])
        z=mix.total();nt=target.total();return .5*sum(abs(mix[k]/z-target[k]/nt) for k in sorted(mix.keys()|target.keys()))
    for arm,s in schedules_by_arm.items():
        q=len(s[0])/(len(s[0])+len(s[1]));metric='default_tv' if arm=='default' else 'fit_tv'
        for j in range(3):assert math.isclose(score(s,j,q),old['panels'][j][metric],abs_tol=1e-12)
    rows=[]
    for i in range(101):
        q=i/100;ds=[]
        for j in (1,2):ds.append(score(schedules_by_arm['fitted'],j,q)-score(schedules_by_arm['default'],j,q))
        rows.append(dict(worker0_share=q,held_deltas=ds,both_better=max(ds)<0))
    intervals=[(g[0]['worker0_share'],g[-1]['worker0_share']) for ok,gg in itertools.groupby(rows,key=lambda row:row['both_better']) if (g:=list(gg)) and ok]
    print(json.dumps(dict(equal_share=rows[50],both_better_grid_intervals=intervals,rows=rows,scope='Fixed common worker share of eligible document draws; not realized windows or runtime. Frozen weights; no refit or training.'),indent=2))

if __name__=='__main__':main()
