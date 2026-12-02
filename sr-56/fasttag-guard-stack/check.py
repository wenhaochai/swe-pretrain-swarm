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
    for line in (here/'pins.txt').read_text().splitlines():
        rev,path = line.split()
        patch = subprocess.check_output(['git','-C',str(repo),'show',rev+':'+path]); subprocess.run(['git','apply','-'],cwd=src,input=patch,check=True)
    p = src/'train.py'; s = p.read_text(); a = 'dist.init_process_group("gloo")'; assert s.count(a)==1
    digests = {name:hashlib.sha256((src/name).read_bytes()).hexdigest() for name in ('train.py','fit_pointer.py')}
    p.write_text(s.replace(a,'dist.init_process_group("gloo",init_method="file://"+os.environ["PROBE_STORE"],rank=rank,world_size=world)'))
    return digests

os.sched_setaffinity(0, sorted(os.sched_getaffinity(0))[:4]); torch.set_num_threads(1)
with tempfile.TemporaryDirectory() as tmp:
    root = Path(tmp); src = root/'src'; ds = root/'fixture'
    h['ns']['export'](archive,1,src); digests=instrument(src); meta = h['fixture'](ds)
    with gzip.open(ds/'train/sessions.jsonl.gz','wt') as f:
        for row in meta: f.write(json.dumps(row)+'\n')
    env = dict(os.environ, NANOTB_ROOT='/task', NANOTB_TOKENIZER=str(ds/'tokenizer.json'), CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', RAYON_NUM_THREADS='1', TOKENIZERS_PARALLELISM='false', WORLD_SIZE='2', GLOO_SOCKET_IFNAME='lo')
    results = []
    for case in ("valid",):
        out = root/case
        cmd = [sys.executable,'-IB',str(src/'train.py'),'--data',str(ds),'--out',str(out),'--seed','56',*h['ns']['FLAGS'],'--ptr_enable','1','--ptr_steps','1','--ptr_force_save','1']
        paths = [root/f'{case}-{i}.log' for i in range(2)]; ps = []
        try:
            for i,path in enumerate(paths):
                with path.open('w') as log:
                    ps.append(subprocess.Popen(cmd,cwd=root,env=dict(env,RANK=str(i),LOCAL_RANK=str(i),PROBE_STORE=str(root/f'store-{case}')),stdout=log,stderr=subprocess.STDOUT))
            deadline = time.monotonic()+480
            for p in ps: p.wait(timeout=max(.01, deadline-time.monotonic()))
        finally:
            for p in ps:
                if p.poll() is None: p.kill(); p.wait()
        logs = [p.read_text() for p in paths]; codes = [p.returncode for p in ps]
        if codes != [0,0]: raise RuntimeError('\n'.join(log[-5000:] for log in logs))
        assert all('Traceback' not in log for log in logs) and '[done]' in logs[0] and '[pointer] fit_steps=1 ' in logs[0]
        cfg = json.loads((out/'config.json').read_text()); s=cfg['train_summary']; assert s['pointer']['saved'] and [x['steps'] for x in s['stages']]==[2,3,1] and s['total_tokens']==7168
        sys.path.insert(0,str(src)); import model
        runner=model.load(str(out),torch.device('cpu')); assert runner.pointer is not None and runner.head_fisher is not None
        for obj in (runner.model,runner.pointer): assert all(torch.isfinite(t).all() for t in obj.state_dict().values())
        assert torch.isfinite(runner.head_fisher).all()
        text='<tool_call>{"arguments":{"command":"echo hello"}}</tool_call>'
        ids=runner.tokenize(text); assert runner.detokenize(ids)==text
        from pointer import call_positions
        x=torch.tensor(ids,dtype=torch.long); positions=call_positions(x,runner._tc_enter_id,runner._tc_leave_id,runner.eot_id); assert positions.numel()>0
        logits=runner.logits(x[None]); assert tuple(logits.shape)==(1,len(ids),cfg['model']['vocab']) and torch.isfinite(logits).all()
        print(json.dumps(dict(exits=codes,stages=[2,3,1],exposure=7168,model_tensors=len(runner.model.state_dict()),pointer_tensors=len(runner.pointer.state_dict()),finite_fisher=True,logits_shape=list(logits.shape),pointer_positions=int(positions.numel()),source_sha256=digests),indent=2))
