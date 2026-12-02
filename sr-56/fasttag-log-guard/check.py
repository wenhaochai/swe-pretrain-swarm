"""Run independent Gloo trainer ranks; do not kill a peer on first nonzero exit."""
import gzip
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import torch

repo, archive, data = (Path(x).resolve() for x in sys.argv[1:])
here = Path(__file__).resolve().parent
parent = subprocess.check_output(['git', '-C', str(repo), 'show', '2ed06198:sr-56/fasttag-late-meta/check.py'])
assert hashlib.sha256(parent).hexdigest() == 'b7b681d3a2a23be2a0927a0b8ae67dd64eacc9b92f2f1e52f95e524c96dbba7b'
h = {}; exec(compile(parent.split(b'torch.set_num_threads(1);')[0], 'late_meta_fixture', 'exec'), h)

def instrument(src):
    p = src/'train.py'
    for patch in (here.parent/'fasttag-handoff-guard/train.patch', here.parent/'fasttag-plan-guard/train.patch', here/'train.patch'):
        subprocess.run(['git', 'apply', str(patch)], cwd=src, check=True)
    assert hashlib.sha256(p.read_bytes()).hexdigest() == 'e9cff0546dbaba65d8c089ec6becc8b36dde05867865de2f9dec005e6aa2599e'
    s = p.read_text()
    replacements = [('dist.init_process_group("gloo")', 'dist.init_process_group("gloo",init_method="file://"+os.environ["PROBE_STORE"],rank=rank,world_size=world)')]
    for label,anchor,n,pred in [('setup','n_params = sum(p.numel()',16,'True'),('step','anll, acnt = args_stats_out',20,'step == 1')]:
        a = ' '*n + anchor
        replacements.append((a, ' '*n + f'if os.environ["PROBE_FAIL"] == "1" and {pred}: raise ValueError("probe: {label} log formatting")\n' + a))
    for a,b in replacements:
        assert s.count(a) == 1; s = s.replace(a,b)
    p.write_text(s)

os.sched_setaffinity(0, sorted(os.sched_getaffinity(0))[:4]); torch.set_num_threads(1)
with tempfile.TemporaryDirectory() as tmp:
    root = Path(tmp); src = root/'src'; ds = root/'fixture'
    h['ns']['export'](archive,1,src); instrument(src); meta = h['fixture'](ds)
    with gzip.open(ds/'train/sessions.jsonl.gz','wt') as f:
        for row in meta: f.write(json.dumps(row)+'\n')
    env = dict(os.environ, NANOTB_ROOT='/task', NANOTB_TOKENIZER=str(ds/'tokenizer.json'), CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', RAYON_NUM_THREADS='1', TOKENIZERS_PARALLELISM='false', WORLD_SIZE='2', GLOO_SOCKET_IFNAME='lo')
    results = []
    for fail in (True, False):
        case = 'injected' if fail else 'valid'; out = root/case
        cmd = [sys.executable,'-IB',str(src/'train.py'),'--data',str(ds),'--out',str(out),'--seed','56',*h['ns']['FLAGS']]
        paths = [root/f'{case}-{i}.log' for i in range(2)]; ps = []
        try:
            for i,path in enumerate(paths):
                with path.open('w') as log:
                    ps.append(subprocess.Popen(cmd,cwd=root,env=dict(env,RANK=str(i),LOCAL_RANK=str(i),PROBE_FAIL=str(int(fail)),PROBE_STORE=str(root/f'store-{case}')),stdout=log,stderr=subprocess.STDOUT))
            deadline = time.monotonic()+480
            for p in ps: p.wait(timeout=max(.01, deadline-time.monotonic()))
        finally:
            for p in ps:
                if p.poll() is None: p.kill(); p.wait()
        logs = [p.read_text() for p in paths]; codes = [p.returncode for p in ps]
        if codes != [0,0]: raise RuntimeError('\n'.join(log[-5000:] for log in logs))
        assert 'Traceback' not in logs[1] and logs[0].count('Traceback (most recent call last):') == 2*int(fail)
        for label in ('setup','step'): assert (f'ValueError: probe: {label} log formatting' in logs[0]) == fail
        assert ('[setup] wall=' in logs[0]) != fail and ('step=   1 stg=' in logs[0]) != fail
        assert 'step=   2 stg=' in logs[0] and '[done]' in logs[0]
        row = dict(case=case, exit_codes=codes, diagnostic_exceptions=2*int(fail))
        s = json.loads((out/'config.json').read_text())['train_summary']; row['stages'] = [x['steps'] for x in s['stages']]; row['exposure'] = s['total_tokens']; assert row['stages'] == [2,3,1] and row['exposure'] == 7168
        w = torch.load(out/'model.pt',map_location='cpu',weights_only=True); row['finite_model_tensors'] = len(w); assert all(torch.isfinite(t).all() for t in w.values()) and torch.isfinite(torch.load(out/'head_fisher.pt',map_location='cpu',weights_only=True)).all()
        results.append(row); print('checked',case,file=sys.stderr,flush=True)
    print(json.dumps(results,indent=2))
