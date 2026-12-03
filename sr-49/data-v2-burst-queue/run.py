"""Group identical Bernoulli draws into early bursts of the trainer's ring depth."""
import importlib.util
import json
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('small',HERE.parent/'data-v2-small-queue/run.py');q=importlib.util.module_from_spec(spec);spec.loader.exec_module(q);d=q.d

def main():
    plan,dt,member=d.schedule_plan();width=d.t.StageLoader.RING_DEPTH;assert width==4
    burst=[(plan[(i//width)*width][0],p) for i,(_,p) in enumerate(plan)];expected=[]
    for rank in range(8):
        rng=np.random.default_rng(31337+7919*(rank+1));draws=[p>0 and rng.random()<p for _,p in plan];counts=[int(sum(draws[i:i+width])) for i in range(0,len(plan),width)]
        expected.append(dict(requests=sum(counts),first=next(at for (at,_),yes in zip(burst,draws,strict=True) if yes),largest=max(counts),multi=sum(n>=2 for n in counts)))
    old=json.loads((q.HERE/'results.json').read_text());rows=d.h.launch(q.worker,burst)
    for r,ex,o in zip(rows,expected,old['rows'],strict=True):assert r['rank']==o['rank'] and r['requests']==o['requests']==ex['requests'] and r['first_request_offset_s']==ex['first']
    summary=q.summarize(rows);print(json.dumps(dict(rows=rows,burst=summary,smooth=old['small'],largest_requested_burst=max(x['largest'] for x in expected),multi_request_bursts=sum(x['multi'] for x in expected),max_advance_s=max(o[0]-b[0] for o,b in zip(plan,burst,strict=True)),gate=summary['misses']==0 and summary['unconsumed']<=old['stock']['unconsumed']/2,scope='All ranks cap12, modeled requests grouped at earliest of each four logical ticks. Probabilities still from original logical ticks to preserve draws; this is a timing stress test, not actual StageLoader behavior. Two live producers per rank, no GPU/actual training. Historical cap40 comparison is smooth demand.'),indent=2))

if __name__=='__main__':main()
