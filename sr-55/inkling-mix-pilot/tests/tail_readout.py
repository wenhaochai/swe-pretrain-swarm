"""python -I -B tests/tail_readout.py train-log-tail.txt (one job/rank-0 log only)."""
import json,math,statistics,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from readout import ARMS,CYCLE


def tail_readout(lines):
    rows={};last=-1
    for line in lines:
        try:r=json.loads(line)
        except json.JSONDecodeError:continue  # wrapper message or cut line, never fabricate a row
        if not isinstance(r,dict) or 'arm' not in r:continue
        i=r['step'];dt=r['step_s']
        if type(i)!=int or i<=last or r['arm']!=(ARMS[i] if i<2 else CYCLE[(i-2)%16]) or not (0<dt<math.inf and math.isfinite(r['loss'])):
            raise ValueError(f'invalid or nonmonotone timing record at {i}')
        rows[i]=dt;last=i
    cycles=[];times={k:[] for k in ARMS}
    for i in rows:
        if i<2 or (i-2)%16 or not all(i+j in rows for j in range(16)):continue
        groups={k:[rows[i+j] for j,label in enumerate(CYCLE) if label==k] for k in ARMS}
        a,b=(statistics.fmean(map(math.log,groups[k])) for k in ARMS)
        cycles.append(dict(first_step=i,speed_ratio=math.exp(a-b)))
        for k in ARMS:times[k].extend(groups[k])
    return dict(scope='visible complete cycles only; not whole-run statistics',visible_rows=len(rows),
                first_visible_step=next(iter(rows),None),last_visible_step=last if rows else None,
                excluded_rows=len(rows)-16*len(cycles),cycles=cycles,
                visible_steps_s={k:1/statistics.median(v) for k,v in times.items()} if cycles else {})

if __name__=='__main__':
    with Path(sys.argv[1]).open() as f:print(json.dumps(tail_readout(f),indent=2))
