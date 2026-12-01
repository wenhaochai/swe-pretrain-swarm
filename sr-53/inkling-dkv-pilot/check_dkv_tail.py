"""Check raw timing interpretation on matched mixed/control CPU stdout files."""
import json,math,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent));from read_dkv_tail import summarize

for control,path in enumerate(sys.argv[1:]):
    lines=Path(path).read_text().splitlines();rows=[json.loads(l) for l in lines if l.startswith('{') and 'dkv_warps' in l];assert [r['step'] for r in rows]==list(range(18))
    lines=[json.dumps(r) for r in rows];r=summarize(['{"kernel":"dkv","max_rank_ms":[123]}']+lines,control);assert r['complete_cycle_starts']==[2] and r['excluded_steps']==2
    for arm in ('four','eight'):
        seconds=math.fsum(row['step_s'] for row in rows[2:] if row['arm']==arm);assert r['slot_seconds'][0][arm]==seconds and r['slot_steps_per_elapsed_second'][arm]==8/seconds
    for clip in (lines[:-1],lines[3:],lines[:8]+lines[9:]):assert not summarize(clip,control)['complete_cycle_starts']
    for bad,mode in [(lines,not control),(lines+[lines[-1]],control),(lines[:3]+[json.dumps(dict(rows[3],arm='eight',dkv_warps=4 if control else 8))],control),([json.dumps({'dkv_warps':4})],control)]:
        try:summarize(bad,mode)
        except ValueError:pass
        else:raise AssertionError('accepted inconsistent record')
    print(r)
assert len(sys.argv)==3
