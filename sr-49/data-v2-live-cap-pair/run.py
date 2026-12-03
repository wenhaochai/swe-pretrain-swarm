"""Measure rank-process CPU seconds during a matched live startup + demand trace."""
import importlib.util
import json
from pathlib import Path
import time

HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('live',HERE.parent/'data-v2-cap12-handoff/run.py');live=importlib.util.module_from_spec(spec);spec.loader.exec_module(live)

class TimedPipe:
    def __init__(self,pipe):self.pipe=pipe;self.start=None
    def recv(self):
        value=self.pipe.recv()
        if isinstance(value,float):self.start=time.process_time()
        return value
    def send(self,value):
        if isinstance(value,dict):value=dict(value,cpu_s=time.process_time()-self.start)
        self.pipe.send(value)
    def close(self):self.pipe.close()

def worker(pipe,path,rank):live.worker(TimedPipe(pipe),path,rank)

def main():
    ref=json.loads((live.HERE/'results.json').read_text());plan,dt,member=live.d.schedule_plan();runs=[]
    for cap in (40,12):
        rows=live.d.h.launch(worker,(cap,ref['first_stage_s'],plan));assert [(r['rank'],r['requests']) for r in rows]==[(r['rank'],r['requests']) for r in ref['rows']]
        totals={k:sum(r[k] for r in rows) for k in (*ref['totals'],'cpu_s')};runs.append(dict(cap=cap,rows=rows,totals=totals))
    print(json.dumps(dict(runs=runs,cpu_ratio=runs[1]['totals']['cpu_s']/runs[0]['totals']['cpu_s'],scope='Sequential 40 then 12, single seed; process CPU summed across eight child ranks from common-start receipt through producer shutdown and accounting, includes consumer validation. Excludes tokenizer fit/load, trainer and GPU. Not elapsed training time or BPB.'),indent=2))

if __name__=='__main__':main()
