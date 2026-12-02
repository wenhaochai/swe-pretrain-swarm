"""Compact full-run record for judge stdout tails; never extrapolate partial cycles."""
import math


def summary(rows, gates, reverse=False, control=False):
    if gates is not None:
        if [g['window'] for g in gates] != [0,1024]:
            raise ValueError('missing gate window')
        for g in gates:
            t = g['max_rank_ms']
            if len(t)!=6 or any(len(r)!=3 or not all(math.isfinite(x) and x>0 for x in r) for r in t):
                raise ValueError('invalid gate event intervals')
    cycles = max(0,len(rows)-2)//16
    stop = 2+16*cycles
    metrics = ('step_s','crop_step_s')
    times = {k:{label:[] for label in ('zero','tail')} for k in metrics}
    for i,r in enumerate(rows):
        phase = i%2 if i<2 else int(4 <= (i-2)%16 < 12)
        slot = ('zero','tail')[phase^int(reverse)]
        if (r['step'],r['slot'],r['route'],r['dkv_warps']) != (i,slot,'zero' if control else slot,4):
            raise ValueError('invalid chronological routing')
        if not (0 < r['step_s'] <= r['crop_step_s'] < math.inf and math.isfinite(r['loss'])):
            raise ValueError('invalid step metrics')
        if 2<=i<stop:
            for k in metrics: times[k][slot].append(r[k])
    return dict(event='drel_final_v1',steps=len(rows),complete_cycles=cycles,excluded=len(rows)-16*cycles,
                reverse=reverse,all_parent=control,gate=gates,
                seconds={k:{s:math.fsum(v) for s,v in d.items()} for k,d in times.items()})
