"""Persist each arm's diagnostics; select identical evaluation text before any fit."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from statistics import median

here=Path(__file__).resolve().parent; sys.path.insert(0,str(here.parent/'tool-loss-repo-confirm'))
from fixture import build

repo,archive,data,dest=map(lambda x:Path(x).resolve(),sys.argv[1:]); dest.mkdir()
with tempfile.TemporaryDirectory() as tmp:
    root=Path(tmp); fixture=root/'eval.jsonl'; meta=build(data,fixture)
    expected=json.loads((here.parent/'tool-loss-repo-confirm'/'results.json').read_text())['fixture']
    assert meta==expected
    (dest/'fixture.json').write_text(json.dumps(meta,indent=2)+'\n'); results=[]
    for seed,order in [(56,(0.06,0.)),(57,(0.,0.06))]:
        arms={}
        for weight in order:
            cmd=[sys.executable,'-IB',str(here/'check.py'),str(repo),str(archive),str(data)]
            run=subprocess.run(cmd,cwd=root,env=dict(os.environ,CHECK_FIXTURE=str(fixture),CHECK_MTP3=str(weight),CHECK_SEED=str(seed)),stdout=subprocess.PIPE,check=True)
            a=json.loads(run.stdout); (dest/f'{seed}-{weight}.json').write_text(json.dumps(a,indent=2)+'\n'); arms[weight]=a
            assert a['fixture']==meta['digest'] and a['arg_bytes']==meta['arg_bytes']; print('finished',seed,weight,a['bpb'],flush=True)
        c,h=arms[.06],arms[0.]; assert all(c[k]==h[k] for k in ('tokenizer','stage','padded','fixture','arg_bytes'))
        assert [r[0] for r in c['rows']]==[r[0] for r in h['rows']]; wins=sum(y[1]<x[1] for x,y in zip(c['rows'],h['rows']))
        assert c['stage']==[10,24,14] and len(c['dt'])==len(h['dt'])==48
        # Full stages; additionally omit the final step containing pointer fit in a sensitivity readout.
        timing={k:{n:median(a['dt'][sl]) for n,a in [('control',c),('mtp2_only',h)]}
                for k,sl in [('stage1',slice(0,10)),('stage3',slice(34,48)),('stage3_no_final',slice(34,47))]}
        results.append(dict(seed=seed,control=c['bpb'],mtp2_only=h['bpb'],median_clock_dt=timing,delta=h['bpb']-c['bpb'],repo_wins=wins,repos=len(c['rows']),stage=c['stage'],padded=c['padded']))
    (dest/'summary.json').write_text(json.dumps(results,indent=2)+'\n'); print(json.dumps(results),flush=True)
