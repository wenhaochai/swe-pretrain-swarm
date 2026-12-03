"""Replay the previous demand trace at the reference's smallest supported queue size."""
import importlib.util
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('demand',HERE.parent/'data-v2-demand-eight/run.py');d=importlib.util.module_from_spec(spec);spec.loader.exec_module(d)

def worker(pipe,path,rank):d.worker(pipe,path,rank,max_queue=12)

def summarize(rows):
    out={k:sum(r[k] for r in rows) for k in ('requests','hits','misses','args','produced')}
    out['unconsumed']=out['produced']-out['hits'];out['minimum_depth']=min(r['min_request_depth'] for r in rows);return out

def main():
    old=json.loads((d.HERE/'results.json').read_text());plan,dt,member=d.schedule_plan();assert (dt,member,len(plan)*8)==(old['step_s'],old['member_s'],old['row_opportunities'])
    rows=d.h.launch(worker,plan);ref=old['rows'];assert len(rows)==len(ref)==8
    for r,o in zip(rows,ref,strict=True):assert all(r[k]==o[k] for k in ('rank','requests','first_request_offset_s'))
    stock,small=map(summarize,(ref,rows));gate=small['misses']==stock['misses']==0 and small['unconsumed']<=stock['unconsumed']/2
    print(json.dumps(dict(rows=rows,stock=stock,small=small,gate=gate,argument_change=small['args']-stock['args'],scope='Real 8-rank CPU queues, two live TRAIN producers each. Same modeled requests/seed as historical cap40 trial; cap12 now (pause thresholds 36 vs 8). Not a contemporaneous wall-time comparison. Two concurrent suppliers can alter delivered content/order; equal hits does not imply equal targets or BPB.'),indent=2))

if __name__=='__main__':main()
