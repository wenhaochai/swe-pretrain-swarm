"""A missing following start is not a zero interstep gap."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent));from clock_cadence import cadence

rows=[dict(step=i,arm=('reference','indexed','indexed','reference')[((i-2)//4)%4],step_s=1.2,loss=2.) for i in range(2,18)]
clock=[dict(step=i+1,t0=i*2.,dt=1.) for i in range(2,19)]
a,=cadence(rows,clock);assert a['by_arm_cadence_s']=={'reference':16,'indexed':16} and a['internal_gap_s']==15 and a['rank0_active_s']==16 and a['max_rank_reported_s']==19.2
assert cadence(rows,clock[:-1])[0]['by_arm_cadence_s'] is None
assert cadence(rows,clock[:4]+clock[5:])==[] and cadence(rows[1:],clock)==[]
for bad in (clock[::-1],clock+[clock[-1]],[dict(clock[0],dt=float('nan'))], [clock[0],dict(clock[1],t0=clock[0]['t0'])]):
    try:cadence(rows,bad)
    except ValueError:pass
    else:raise AssertionError('invalid clock accepted')
print('complete, truncated, missing, invalid clock regressions passed')
