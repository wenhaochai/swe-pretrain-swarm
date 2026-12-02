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
    assert hashlib.sha256(p.read_bytes()).hexdigest() == '7ad53a4fde3f52b3b3d50ba218de4405d2af63ceaba62bb48298f079004d39e0'
    s = p.read_text()
    replacements = [
        ('dist.init_process_group("gloo")', 'dist.init_process_group("gloo",init_method="file://"+os.environ["PROBE_STORE"],rank=rank,world_size=world)'),
        ('            value = float(clock.total())', '            if os.environ.get("INJECT_CLOCK") == "1": raise ValueError("probe: clock read")\n            value = float(clock.total())'),
        ('        dist.broadcast(ctrl_t, src=0)', '        if rank == 0: print("[clock_send]", float(ctrl_t.item()), flush=True)\n        dist.broadcast(ctrl_t, src=0)'),
        ('    if value < 0 or not math.isfinite(value):', '    print("[clock_received]", rank, value, flush=True)\n    if value < 0 or not math.isfinite(value):'),
        ('if args.max_steps == 0 and not near_boundary:', 'if (args.max_steps == 0 and not near_boundary) or os.environ["PROBE_CASE"] == "stage":'),
    ]
    for label,var,n in [('near','new_tot',16),('stage','elapsed_s',20)]:
        a = ' '*n + var + ' = _sync_clock_total(ctrl_t, rank, use_ddp)'
        replacements.append((a, ' '*n + f'os.environ["INJECT_CLOCK"] = str(int(os.environ["PROBE_CASE"] == "{label}"))\n' + a))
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
    for case in ("near", "stage", "valid"):
        fail = case != "valid"; out = root/case
        cmd = [sys.executable,'-IB',str(src/'train.py'),'--data',str(ds),'--out',str(out),'--seed','56',*h['ns']['FLAGS']]
        paths = [root/f'{case}-{i}.log' for i in range(2)]; ps = []
        try:
            for i,path in enumerate(paths):
                with path.open('w') as log:
                    ps.append(subprocess.Popen(cmd,cwd=root,env=dict(env,RANK=str(i),LOCAL_RANK=str(i),PROBE_CASE=case,PROBE_STORE=str(root/f'store-{case}')),stdout=log,stderr=subprocess.STDOUT))
            deadline = time.monotonic()+480
            for p in ps: p.wait(timeout=max(.01, deadline-time.monotonic()))
        finally:
            for p in ps:
                if p.poll() is None: p.kill(); p.wait()
        logs = [p.read_text() for p in paths]; codes = [p.returncode for p in ps]
        import re
        reads = [[float(x) for x in re.findall(rf'^\[clock_received\] {i} (\S+)$',log,re.M)] for i,log in enumerate(logs)]
        if not reads[0] or reads[0]!=reads[1]: raise RuntimeError('\n'.join(log[-5000:] for log in logs))
        row = dict(case=case, reads_per_rank=len(reads[0]), all_reads_match=True, exit_codes=codes)
        if fail:
            assert codes == [1,1] and reads[0][-1] == -1.0 and all(x>=0 for x in reads[0][:-1])
            assert (len(reads[0]) == 1) == (case == "near")
            assert logs[0].index('Traceback (most recent call last):') < logs[0].index('ValueError: probe: clock read') < logs[0].index('[clock_send] -1.0')
            for i,log in enumerate(logs):
                assert log.index(f'[clock_received] {i} -1.0') < log.index('RuntimeError: training clock total unavailable')
            assert not any((out/name).exists() for name in ('model.pt','head_fisher.pt','config.json'))
        else:
            assert all(x>=0 for x in reads[0]) and codes == [0,0] and not any('Traceback' in log for log in logs)
            s = json.loads((out/'config.json').read_text())['train_summary']; row['stages'] = [x['steps'] for x in s['stages']]; row['exposure'] = s['total_tokens']; assert row['stages'] == [2,3,1] and row['exposure'] == 7168
            w = torch.load(out/'model.pt',map_location='cpu',weights_only=True); row['finite_model_tensors'] = len(w); assert all(torch.isfinite(t).all() for t in w.values()) and torch.isfinite(torch.load(out/'head_fisher.pt',map_location='cpu',weights_only=True)).all()
        results.append(row); print('checked',case,file=sys.stderr,flush=True)
    print(json.dumps(results,indent=2))
