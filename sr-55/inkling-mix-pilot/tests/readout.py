"""Offline readout: python -I -B tests/readout.py /path/to/mix_timing.json"""
import json,math,statistics,sys
from pathlib import Path

ARMS=('reference','ordered')
CYCLE=(ARMS[0],)*4+(ARMS[1],)*8+(ARMS[0],)*4

def readout(trace):
    rows=trace['steps']
    for i,r in enumerate(rows):
        expected=ARMS[i] if i<2 else CYCLE[(i-2)%16]
        if r['step']!=i or r['arm']!=expected or not (0<r['step_s']<math.inf and math.isfinite(r['loss'])):
            raise ValueError(f'invalid step {i}')
    count=max(0,len(rows)-2)//16
    used=rows[2:2+16*count]
    def durations(group,k):return [r['step_s'] for r in group if r['arm']==k]
    rates={k:1/statistics.median(durations(used,k)) for k in ARMS} if used else {}
    if trace['complete_cycles']!=count or rates!=trace['steps_per_second']:
        raise ValueError('trace summary does not match complete cycles')
    contrasts=[]
    for i in range(0,len(used),16):
        cycle=used[i:i+16]
        a,b=(statistics.fmean(map(math.log,durations(cycle,k))) for k in ARMS)
        contrasts.append(a-b)
    return dict(complete_cycles=count,excluded_warmup=min(2,len(rows)),excluded_tail=max(0,len(rows)-2)-len(used),
                trainer_steps_s=rates,cycle_speed_ratios=list(map(math.exp,contrasts)),
                ordered_faster_cycles=sum(d>0 for d in contrasts),
                geometric_speed_ratio=math.exp(statistics.fmean(contrasts)) if contrasts else None)

if __name__=='__main__':print(json.dumps(readout(json.loads(Path(sys.argv[1]).read_text())),indent=2))
