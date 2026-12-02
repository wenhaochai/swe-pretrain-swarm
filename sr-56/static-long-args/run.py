"""Fix the new panel before either fit; check each checkpoint on the old panel, too."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

here=Path(__file__).resolve().parent
sys.path.insert(0,str(here)); from panel import make
repo,data,control,no_repeat,dest=[Path(x).resolve() for x in sys.argv[1:]]
ref=json.loads((here.parent/'static-span-pair/preflight.json').read_text())
dest.mkdir(); arms={}
with tempfile.TemporaryDirectory() as td:
    root=Path(td); fixture=root/'fixture'; fixture.mkdir(); manifest=make(data,fixture)
    (dest/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n'); print('fixture',manifest,flush=True)
    for arm, archive in [('control',control),('no_repeat',no_repeat)]:
        cmd=[sys.executable,'-IB',str(here/'check.py'),str(repo),str(archive),str(data)]
        a=json.loads(subprocess.check_output(cmd,cwd=root,env=dict(os.environ,CHECK_ARM=arm,CHECK_FIXTURE=str(fixture))))
        assert all(a[k]==ref[arm][k] for k in ('seed','stage','padded','source_tokens','tokenizer','vocab'))
        assert all(a['panels']['third'][k]==v for k,v in ref[arm]['panels']['third'].items())
        x=a['panels']['long']; assert x['bytes']==manifest['arg_bytes'] and x['digest']==manifest['digest'] and len(x['rows'])==manifest['sessions']
        (dest/(arm+'.json')).write_text(json.dumps(a,indent=2)+'\n'); arms[arm]=x; print(arm,x['bpb'],flush=True)
x,y=arms.values(); assert [r[0] for r in x['rows']]==[r[0] for r in y['rows']]
wins=sum(b[1]<a[1] for a,b in zip(x['rows'],y['rows'])); out={k:{f:v for f,v in row.items() if f!='rows'} for k,row in arms.items()}
(dest/'result.json').write_text(json.dumps(dict(manifest=manifest,arms=out,delta=y['bpb']-x['bpb'],repo_wins=wins),indent=2)+'\n')
