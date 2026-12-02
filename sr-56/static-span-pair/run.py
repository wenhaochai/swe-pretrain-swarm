"""Check the exact packed bytes through real training and scoring, against the prior measurements."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

here=Path(__file__).resolve().parent; prior=here.parent/'static-span-fit-confirm'; sys.path.insert(0,str(prior)); from fixture import build
repo,data,control,no_repeat,dest=(Path(a).resolve() for a in sys.argv[1:]); dest.mkdir(); expected=json.loads((prior/'results.json').read_text()); ref=next(r for r in expected['pairs'] if r['seed']==56)
with tempfile.TemporaryDirectory() as td:
    root=Path(td); fixture=root/'fixture'; fixture.mkdir(); assert build(data,fixture)==expected['fixture']
    for arm, archive in [('control',control),('no_repeat',no_repeat)]:
        env=dict(os.environ,CHECK_ARM=arm,CHECK_FIXTURE=str(fixture)); cmd=[sys.executable,'-IB',str(here/'check.py'),str(repo),str(archive),str(data)]
        a=json.loads(subprocess.check_output(cmd,env=env,cwd=root)); assert a['vocab']==ref['vocab'] and a['padded']==ref['padded'] and a['stage']==ref['stage']
        for k,v in a['panels'].items():
            assert v['bpb']==ref['panels'][k][arm] and v['digest']==expected['fixture']['panels'][k]['digest'] and v['arg_tokens']==ref['panels'][k]['arg_tokens'][int(arm=='no_repeat')]
            v.pop('rows')
        (dest/(arm+'.json')).write_text(json.dumps(a,indent=2)+'\n'); print(arm,a['panels']['third']['bpb'],flush=True)
