"""Clipped, damaged, duplicated and interleaved diagnostic lines; no H100 data."""
import json,math,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from tail_readout import tail_readout

def record(i):
    k='ordered' if i==1 or (i>=2 and 6<=(i-2)%16+2<14) else 'reference'
    return dict(step=i,arm=k,step_s=math.exp(i*.01)/(1.2 if k=='ordered' else 1),loss=1.)
lines=[json.dumps(record(i)) for i in range(55)]
for a in range(56):
    for b in range(a,56):
        got=tail_readout(['truncated...','{"setup": true}',*lines[a:b],'warning: complete'])
        expected=[i for i in (2,18,34) if a<=i and i+16<=b]
        assert [r['first_step'] for r in got['cycles']]==expected
        assert all(math.isclose(r['speed_ratio'],1.2) for r in got['cycles'])
        assert bool(got['visible_steps_s'])==bool(expected) and got['excluded_rows']==b-a-16*len(expected)
for j in range(2,50):
    damaged=lines.copy();damaged[j]=damaged[j][1:];got=tail_readout(damaged)
    assert [r['first_step'] for r in got['cycles']]==[i for i in (2,18,34) if not i<=j<i+16]
for new in [lines+[lines[-1]],lines+[lines[3]],lines[:2]+[json.dumps(dict(record(2),arm='ordered'))], [json.dumps(dict(record(0),step_s=0))]]:
    try:tail_readout(new)
    except ValueError:pass
    else:raise AssertionError('invalid stream accepted')
p=Path(__file__).resolve().parents[1]/'attempt.json';rows=json.loads(p.read_text())['cpu_smoke']['steps'];assert tail_readout(map(json.dumps,rows))['cycles']==[]
print('PASS: 1596 clipped ranges, 48 missing records, 4 invalid streams, real four-step smoke')
