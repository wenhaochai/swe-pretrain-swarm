"""Offline timing accounting. Supply matching rank-0 logs from the same pilot run."""
import json,math,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from read_timing_tail import readout


def cadence(trace,clock):
    report=readout(map(json.dumps,trace));steps={r['step']:r for r in trace};marks={}
    for r in clock:
        if 'event' in r:continue
        i=r['step'];t,d=r['t0'],r['dt']
        if type(i)!=int or i<1 or (marks and i-1<=next(reversed(marks))):raise ValueError('invalid one-based clock sequence')
        if not all(type(x) in (float,int) and math.isfinite(x) for x in (t,d)) or t<0 or d<=0:raise ValueError('invalid clock duration')
        if marks and t<sum(next(reversed(marks.values())))-2e-6:raise ValueError('overlapping clock intervals')
        marks[i-1]=(t,d)
    cycles=[]
    for s in report['complete_cycle_starts']:
        if not all(i in marks for i in range(s,s+16)):continue
        stop=s+16;ds=math.fsum(marks[i][1] for i in range(s,stop));span=sum(marks[stop-1])-marks[s][0]
        row=dict(start=s,rank0_active_s=ds,max_rank_reported_s=math.fsum(steps[i]['step_s'] for i in range(s,stop)),internal_gap_s=span-ds,first_start_to_last_stop_s=span,by_arm_cadence_s=None)
        if stop in marks:
            row['by_arm_cadence_s']={arm:math.fsum(marks[i+1][0]-marks[i][0] for i in range(s,stop) if steps[i]['arm']==arm) for arm in ('reference','indexed')}
        cycles.append(row)
    return cycles


if __name__=='__main__':
    root=Path(sys.argv[1]);print(json.dumps(cadence(json.loads((root/'ce_timing.json').read_text())['steps'],map(json.loads,(root/'clock.jsonl').read_text().splitlines()))))
