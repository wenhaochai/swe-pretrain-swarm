"""Per-rank diagnostic launcher, kept outside the static recipe."""
import json
import os
from pathlib import Path
import sys
from time import perf_counter_ns

recipe=Path(sys.argv.pop(1)).resolve(); dest=Path(sys.argv.pop(1)).resolve()
sys.path.insert(0,str(recipe))
import train

rows=[]; n_loader=0
Base=train.StageLoader


class ObservedLoader(Base):
    def __init__(self,*args,**kwargs):
        global n_loader
        self.number=n_loader; n_loader+=1
        super().__init__(*args,**kwargs)
        self.fetching=False
        get=self.q.get
        def observed_get(*a,**kw):
            if not self.fetching: return get(*a,**kw)
            start=perf_counter_ns(); item=get(*a,**kw)
            self.ready_ns+=perf_counter_ns()-start
            self.nget+=1
            return item
        self.q.get=observed_get

    def next(self,device):
        self.fetching=True; self.ready_ns=0; self.nget=0
        try:
            start=perf_counter_ns(); batch=super().next(device); elapsed=perf_counter_ns()-start
        finally: self.fetching=False
        rows.append([self.number,self.T,self.B,self.nget,self.ready_ns,elapsed]); return batch


train.StageLoader=ObservedLoader
train.main()
with (dest/('rank-'+os.environ['RANK']+'.json')).open('x') as f: json.dump(rows,f)
