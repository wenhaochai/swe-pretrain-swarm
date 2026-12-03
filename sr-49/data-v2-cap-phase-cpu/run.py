"""Attribute feeder-process CPU to live phases; reverse the previous capacity order."""
import importlib.util
import json
from pathlib import Path
import time
from unittest.mock import patch

HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('pair',HERE.parent/'data-v2-live-cap-pair/run.py');pair=importlib.util.module_from_spec(spec);spec.loader.exec_module(pair);live=pair.live

def worker(pipe,path,rank):
    marks={};base=live.t.ES.ExtraWindowStream
    def mark(name,s):
        marks[name]=(time.process_time(),s.wins_produced)
    class Observed(base):
        def start(self):mark('start',self);return super().start()
        def set_target_T(self,T):mark('switch',self);return super().set_target_T(T)
        def try_pop_window(self,T):
            if 'first_request' not in marks:mark('first_request',self)
            return super().try_pop_window(T)
    class Pipe:
        def recv(self):return pipe.recv()
        def send(self,value):
            if isinstance(value,dict):
                marks['done']=(time.process_time(),value['produced']);assert list(marks)==['start','switch','first_request','done'];points=list(marks.values());value['phase_cpu_s']=[b[0]-a[0] for a,b in zip(points,points[1:])];value['phase_produced']=[b[1]-a[1] for a,b in zip(points,points[1:])];assert sum(value['phase_produced'])==value['produced']
            pipe.send(value)
        def close(self):pipe.close()
    with patch.object(live.t.ES,'ExtraWindowStream',Observed):live.worker(Pipe(),path,rank)

def main():
    prior=json.loads((pair.HERE/'results.json').read_text());ref=json.loads((live.HERE/'results.json').read_text());plan,_,_=live.d.schedule_plan();runs=[]
    for cap in (12,40):
        rows=live.d.h.launch(worker,(cap,ref['first_stage_s'],plan));assert [(r['rank'],r['requests']) for r in rows]==[(r['rank'],r['requests']) for r in ref['rows']];runs.append(dict(cap=cap,rows=rows,cpu_s=list(map(sum,zip(*(r['phase_cpu_s'] for r in rows)))),produced=list(map(sum,zip(*(r['phase_produced'] for r in rows))))))
    delta=[a-b for a,b in zip(runs[1]['cpu_s'],runs[0]['cpu_s'])];print(json.dumps(dict(runs=runs,phases=['start to length switch','switch to first request per rank','first request through shutdown'],cap40_minus_cap12_cpu_s=delta,prior_order_cpu_ratio=prior['cpu_ratio'],scope='Single repeated seed in reverse order. Clock counts all CPU in each rank process, including producer threads and target validation, not GPU wall time. Per-rank first request is matched across capacities but not simultaneous across ranks.'),indent=2))

if __name__=='__main__':main()
