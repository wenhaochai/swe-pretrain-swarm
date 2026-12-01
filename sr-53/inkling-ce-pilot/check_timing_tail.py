"""Check the offline readout on archived CPU stdout and truncated/sparse variants."""
import json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from read_timing_tail import readout

root=Path(sys.argv[1])
for arm in ('mixed','control'):
    trace=json.loads((root/arm/'ce_timing.json').read_text());rows=trace['steps']
    report=readout((root/(arm+'.log')).read_text().splitlines());assert report['steps_per_second']==trace['steps_per_second'] and report['complete_cycle_starts']==[2]
    # Reuse measured rows to exercise absolute indexing, not for any timing claim.
    extended=rows+[dict(r,step=r['step']+16) for r in rows[2:]]
    def test(rs):return readout(map(json.dumps,rs))
    for lo in range(35):
        for hi in range(lo,35):
            out=test(extended[lo:hi]);want=[s for s in (2,18) if lo<=s and s+16<=hi]
            assert out['complete_cycle_starts']==want and bool(out['steps_per_second'])==bool(want)
    assert test(extended[:8]+extended[9:])['complete_cycle_starts']==[18]
    assert readout(['{"step":',*map(json.dumps,extended[3:33]),'{"arm":'])['steps_per_second']=={}
    for bad in (rows+[rows[-1]],rows[::-1],rows[:2]+[dict(rows[2],arm='indexed')],
                [dict(rows[0],loss=float('nan'))],[dict(rows[0],step_s=0)]):
        try:test(bad)
        except ValueError:pass
        else:raise AssertionError('invalid trace accepted')
    # Two cycles with one slow reference update: median rates tie, elapsed rates do not.
    slow=[dict(r,step_s=17 if r['step']==2 else 1) for r in extended]
    out=test(slow);assert out['steps_per_second']==dict(reference=1,indexed=1)
    assert out['cycle_seconds']==[dict(reference=24,indexed=8),dict(reference=8,indexed=8)]
    assert out['elapsed_steps_per_second']==dict(reference=0.5,indexed=1)
    assert test(slow[3:])['elapsed_steps_per_second']==dict(reference=1,indexed=1)
    assert test(slow[:17])['elapsed_steps_per_second']=={}
    print(arm,report)
