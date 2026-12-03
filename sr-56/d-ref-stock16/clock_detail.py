"""Optional per-step analysis if the judge's raw rank-zero clock is available."""
import hashlib
import json
import math
from pathlib import Path
import statistics
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from compare import arm,require,num


def detail(text,footer,expected_clock):
    events=[json.loads(l) for l in text.splitlines() if l.strip()];require(bool(events),'empty clock')
    h=events.pop(0);require(h.get('event')=='init' and h.get('world_size')==8 and h.get('clock_sha256')==expected_clock,'clock source or world mismatch')
    end=events.pop() if events and events[-1].get('event')=='end' else None
    rows=footer['stages'][0];require(len(events)==sum(r['steps'] for r in rows),'incomplete clock')
    total=last_stop=0.;offset=0;result=[]
    for row in rows:
        group=events[offset:offset+row['steps']];samples=[];first=None
        for i,e in enumerate(group,offset+1):
            require(type(e.get('step')) is int and e['step']==i and 'event' not in e,'reordered clock')
            t,dt,s=(e.get(k) for k in ('t0','dt','total'));require(all(num(v) for v in (t,dt,s)) and t>=0 and dt>0,'invalid clock interval')
            # t0, dt, total are independently rounded to six decimal places.
            require(t>=last_stop-.00000151 and abs(s-total-dt)<=.00000151,'overlapping or inconsistent clock interval')
            if first is None:first=t
            samples.append(dt);total=s;last_stop=t+dt
        # end_s is float32 broadcast then rounded to centiseconds in the trainer.
        require(abs(total-row['end_s'])<=.005001+abs(total)*2**-24,'stage boundary disagrees with clock')
        span=last_stop-first;active=sum(samples);n=len(samples);offset+=n
        result.append(dict(stage=row['stage'],steps=n,global_tokens_per_step=row['B']*row['T'],clock_mean_ms=1000*active/n,clock_median_ms=1000*statistics.median(samples),clock_p90_ms=1000*sorted(samples)[math.ceil(.9*n)-1],within_stage_gap_s=span-active))
    if end is not None:require(end.get('steps')==offset and end.get('total')==total and end.get('last_dt')==events[-1]['dt'],'incorrect clock end')
    return result


if __name__=='__main__':
    _,tiles,stdout,official,clock=sys.argv;footer=arm(Path(stdout).read_text(),json.loads(Path(official).read_text()),int(tiles));sha=hashlib.sha256(Path('/task/nanotb/clock.py').read_bytes()).hexdigest()
    print(json.dumps(detail(Path(clock).read_text(),footer,sha),indent=2))
