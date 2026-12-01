"""Known ratios under affine log-duration drift. No training data or GPU results."""
import json,math,statistics,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from readout import readout

def fixture(n):
    rows=[]
    for i in range(n):
        arm='ordered' if i==1 or (i>=2 and 4<=(i-2)%16<12) else 'reference'
        dt=math.exp(.07*i)/(1.25 if arm=='ordered' else 1)
        rows.append(dict(step=i,arm=arm,step_s=dt,loss=1.0))
    c=max(0,n-2)//16;timed=rows[2:2+16*c];rates={}
    if timed:
        for k in ['reference','ordered']:rates[k]=1/statistics.median([r['step_s'] for r in timed if r['arm']==k])
    return dict(steps=rows,complete_cycles=c,steps_per_second=rates)

for n in range(67):
    trace=fixture(n);got=readout(trace);k=max(0,n-2)//16
    assert got['complete_cycles']==k and got['ordered_faster_cycles']==k and got['excluded_tail']==max(0,n-2)%16
    assert all(math.isclose(x,1.25,rel_tol=1e-12) for x in got['cycle_speed_ratios'])
    if k:assert math.isclose(got['geometric_speed_ratio'],1.25,rel_tol=1e-12)
    else:assert got['geometric_speed_ratio'] is None
for bad in ['wrong_arm','bad_summary','negative_time','missing_row']:
    trace=fixture(34)
    if bad=='wrong_arm':trace['steps'][7]['arm']='reference'
    elif bad=='bad_summary':trace['steps_per_second']['ordered']*=2
    elif bad=='negative_time':trace['steps'][11]['step_s']=-1
    else:del trace['steps'][10]
    try:readout(trace)
    except ValueError:pass
    else:raise AssertionError(bad)
# Apply to the published real smoke trace: no complete cycle, hence no speed estimate.
a=json.loads((Path(__file__).resolve().parents[1]/'attempt.json').read_text());summary=readout(dict(steps=a['cpu_smoke']['steps'],complete_cycles=0,steps_per_second={}))
assert summary['geometric_speed_ratio'] is None and summary['excluded_tail']==2
print('PASS: 67 prefix lengths, 4 invalid traces rejected, published CPU smoke insufficient')
