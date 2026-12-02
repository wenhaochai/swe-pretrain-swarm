"""Compare two fresh zero-beta fits to saved full per-repository control rows."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

here=Path(__file__).resolve().parent
prior=here.parent/'static-span-fit-confirm'
sys.path.insert(0,str(prior)); from fixture import build
repo,archive,data,controls,dest=[Path(x).resolve() for x in sys.argv[1:]]
dest.mkdir(); expected=json.loads((prior/'results.json').read_text())
with tempfile.TemporaryDirectory() as td:
    root=Path(td); fixture=root/'fixture'; fixture.mkdir(); assert build(data,fixture)==expected['fixture']
    for seed in (56,57):
        c=json.loads((controls/f'{seed}-0.1.json').read_text()); assert c['tc_frac']==.1 and c['seed']==seed
        ref=next(x for x in expected['pairs'] if x['seed']==seed)
        cmd=[sys.executable,'-IB',str(here/'check.py'),str(repo),str(archive),str(data)]
        a=json.loads(subprocess.check_output(cmd,cwd=root,env=dict(os.environ,CHECK_ARM='control',CHECK_SEED=str(seed),CHECK_FIXTURE=str(fixture))))
        assert a['seed']==seed and a['beta_conj_max']==0 and a['mapped_vocab']>0
        assert all(a[k]==c[k] for k in ('tokenizer','stage','padded','vocab','source_tokens'))
        out={k:a[k] for k in ('seed','beta_conj_max','mapped_vocab','tokenizer','stage','padded','vocab','source_tokens')}; out['panels']={}
        for k,x in a['panels'].items():
            y=c['panels'][k]; assert all(x[f]==y[f] for f in ('digest','bytes','arg_tokens','tokens','checks')) and x['checks']>0
            assert y['bpb']==ref['panels'][k]['control'] and y['digest']==expected['fixture']['panels'][k]['digest']
            assert len(x['rows'])==len(y['rows'])==48 and all(b[0]==d[0] for b,d in zip(x['rows'],y['rows']))
            out['panels'][k]=dict(control=y['bpb'],zero=x['bpb'],delta=x['bpb']-y['bpb'],wins=sum(b[1]<d[1] for b,d in zip(x['rows'],y['rows'])),bytes=x['bytes'],targets=x['arg_tokens'],mapped_eval=x['mapped_eval_arg_tokens'],checks=x['checks'],digest=x['digest'])
        (dest/f'{seed}.json').write_text(json.dumps(out,indent=2)+'\n'); print(seed,out['panels'],flush=True)
