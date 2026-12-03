"""Use the mounted clock writer on deterministic synthetic intervals, never device timings."""
import copy
import json
from pathlib import Path
import sys
import tempfile
from unittest.mock import patch

sys.path[:0]=[str(Path(__file__).resolve().parent),'/task']
from nanotb import clock
from clock_detail import detail
from compare import SHAPES


def run():
    with tempfile.TemporaryDirectory() as t:
        with patch.object(clock,'_sync'),patch.object(clock,'_dist',return_value=None),patch.object(clock,'_rank',return_value=0),patch.object(clock,'_S',None),patch.object(clock,'budget_seconds',return_value=10.),patch.object(clock.time,'perf_counter',side_effect=[0.,1.,1.125,2.,2.375,3.,3.75,5.,5.25,6.,6.125,7.,7.5]):
            s=clock.init(t)
            for _ in range(6):clock.start();assert clock.stop()
            s.f.close()
        events=[json.loads(l) for l in (Path(t)/'clock.jsonl').read_text().splitlines()];assert events[0]['world_size']==1;events[0]['world_size']=8 # parser fixture, not eight actual ranks
    def dump(es):return '\n'.join(map(json.dumps,es))
    sha=clock.source_sha256(); rows=[dict(stage=i,B=b,T=l,steps=2,end_s=round(events[i*2]['total'],2)) for i,(b,l) in enumerate(SHAPES,1)];f=dict(stages=[rows]);res=detail(dump(events),f,sha)
    assert [r['clock_median_ms'] for r in res]==[250.,500.,312.5] and [r['clock_p90_ms'] for r in res]==[375.,750.,500.] and [r['within_stage_gap_s'] for r in res]==[.875,1.25,.875]
    end=dict(event='end',steps=6,total=events[-1]['total'],last_dt=.5);assert detail(dump(events+[end]),f,sha)==res
    def reject(es,foot=f):
        try:detail(dump(es),foot,sha)
        except ValueError:return
        raise AssertionError('bad clock accepted')
    reject(events[:-1]);reject([*events,end|{'steps':5}]);bad=copy.deepcopy(f);bad['stages'][0][1]['end_s']+=.02;reject(events,bad)
    for idx,key,v in [(0,'world_size',1),(0,'clock_sha256','bad'),(1,'step',True),(2,'step',1),(2,'dt',float('nan')),(2,'t0',1.),(3,'total',99.)]:
        es=copy.deepcopy(events);es[idx][key]=v;reject(es)
    print('mounted-writer synthetic medians, p90, gaps, optional end and ten rejection checks passed')


if __name__=='__main__':run()
