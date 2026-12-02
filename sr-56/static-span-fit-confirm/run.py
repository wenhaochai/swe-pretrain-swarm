"""Fit four fresh models after pinning two panels that share neither sessions nor repository labels."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

here=Path(__file__).resolve().parent; sys.path.insert(0,str(here))
from fixture import build
repo,archive,data,dest=map(lambda x:Path(x).resolve(),sys.argv[1:]); dest.mkdir()
old=json.loads((here.parent/'fasttag-tokenizer-span-fit'/'results.json').read_text())
with tempfile.TemporaryDirectory() as tmp:
    root=Path(tmp); fixtures=root/'eval'; fixtures.mkdir(); meta=build(data,fixtures)
    assert all(meta['panels'][k]==old['fixture']['panels'][k] for k in ('old','fresh'))
    (dest/'fixture.json').write_text(json.dumps(meta,indent=2)+'\n'); results=[]
    for seed, order in [(56,(.1,0.)),(57,(0.,.1))]:
        arms={}
        for frac in order:
            cmd=[sys.executable,'-IB',str(here/'check.py'),str(repo),str(archive),str(data)]
            run=subprocess.run(cmd,cwd=root,env=dict(os.environ,CHECK_FIXTURE=str(fixtures),CHECK_SEED=str(seed),CHECK_TC_FRAC=str(frac)),stdout=subprocess.PIPE,check=True)
            a=json.loads(run.stdout); (dest/f'{seed}-{frac}.json').write_text(json.dumps(a,indent=2)+'\n'); arms[frac]=a
            for k,v in a['panels'].items(): assert v['digest']==meta['panels'][k]['digest'] and v['bytes']==meta['panels'][k]['arg_bytes']
            print('finished',seed,frac,a['panels']['third']['bpb'],flush=True)
        c,h=arms[.1],arms[0.]; assert c['tokenizer']!=h['tokenizer'] and all(c[k]==h[k] for k in ('vocab','stage','padded'))
        assert c['fit_counts'][:2]==h['fit_counts'][:2] and c['source_tokens']==h['source_tokens']
        panels={}
        for k in ('third','fresh'):
            x,y=c['panels'][k],h['panels'][k]; assert [a[0] for a in x['rows']]==[a[0] for a in y['rows']]
            panels[k]=dict(control=x['bpb'],no_repeat=y['bpb'],delta=y['bpb']-x['bpb'],arg_tokens=[x['arg_tokens'],y['arg_tokens']],repo_wins=sum(b[1]<a[1] for a,b in zip(x['rows'],y['rows'])),checks=[x['checks'],y['checks']])
        results.append(dict(seed=seed,source_tokens=c['source_tokens'],fit_counts=[c['fit_counts'],h['fit_counts']],panels=panels,stage=c['stage'],padded=c['padded'],vocab=c['vocab']))
    (dest/'summary.json').write_text(json.dumps(results,indent=2)+'\n'); print(json.dumps(results),flush=True)
