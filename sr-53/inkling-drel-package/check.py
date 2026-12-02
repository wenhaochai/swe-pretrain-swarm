"""Preflight an archive against its rebuilt sources; run from outside both trees."""
import hashlib
import json
import math
import os
from pathlib import Path
import socket
import subprocess
import sys
import tarfile

import numpy as np
import torch

archive, staged, work = map(Path, sys.argv[1:])
work.mkdir()
src = work/'archive'
src.mkdir()
expected = {p.name for p in staged.glob('*.py')}
with tarfile.open(archive) as f:
    members = f.getmembers()
    assert len(members) == len(expected) == 10 and {m.name for m in members} == expected
    for m in members:
        assert m.isreg() and Path(m.name).name == m.name
        data = f.extractfile(m).read()
        assert data == (staged/m.name).read_bytes()
        (src/m.name).write_bytes(data)

with socket.socket() as s:
    s.bind(('127.0.0.1', 0)); port = s.getsockname()[1]
out = work/'ckpt'
env = dict(os.environ, CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', GLOO_SOCKET_IFNAME='lo', NANOTB_MODE='speedrun', PYTHONDONTWRITEBYTECODE='1')
env.pop('NANOTB_TRAIN_SECONDS', None)
cmd = [sys.executable, '-IB', '-m', 'torch.distributed.run', '--rdzv-backend=static', '--master-addr=127.0.0.1', f'--master-port={port}', '--nproc-per-node=2', str(src/'train.py'), '--cpu-smoke', '--data', '/data', '--out', str(out), '--seed', '5380']
subprocess.run(cmd, env=env, check=True, timeout=300)
timing = json.loads((out/'drel_timing.json').read_text()); rows = timing['steps']
assert timing['complete_cycles'] == 1 and len(rows) == 18
for i, r in enumerate(rows):
    route = 'tail' if i==1 or 6<=i<14 else 'zero'
    assert (r['step'], r['slot'], r['route'], r['dkv_warps']) == (i, route, route, 4)
    assert math.isfinite(r['loss']) and 0 < r['step_s'] <= r['crop_step_s'] < math.inf
clock = [json.loads(x) for x in (out/'clock.jsonl').read_text().splitlines()]
assert clock[0]['world_size'] == 2 and [r['step'] for r in clock[1:]] == list(range(1,19))
sys.path.insert(0, str(src)); sys.path.append('/task')
import model as M
from nanotb.bpb import causal_check, stateless_probe_init, stateless_probe_check

torch.set_num_threads(1)
tokens = np.memmap('/data/train/tokens.bin', np.uint32, 'r')
for lo in range(0,len(tokens),65536):
    ends = np.flatnonzero(tokens[lo:lo+65536] == M.EOS_ID) + lo
    ends = ends[(ends>=32) & (ends<len(tokens)-128)]
    if len(ends): break
else: raise AssertionError('no eligible train boundary')
e = int(ends[0]); ids = tokens[e-31:e+33].astype(np.int64).tolist(); x = torch.tensor([ids]); y = torch.tensor(tokens[e+33:e+97].astype(np.int64))[None]
with torch.no_grad():
    model = M.load(str(out), 'cpu').eval(); a = model.logits(x)
    state = stateless_probe_init(model, ids, 'cpu', max_window=64, max_pos=13)
    assert torch.isfinite(model.logits(y)).all() and stateless_probe_check(model,state,'cpu')['ok']
    assert torch.equal(a,model.logits(x)) and torch.equal(a,M.load(str(out),'cpu').eval().logits(x))
    assert torch.isfinite(a).all() and a.shape == (1,64,128256)
    check = causal_check(model,ids,'cpu',seed=5363,max_window=64)
    assert check['ok'] and len(check['checks'])==8
print(json.dumps(dict(archive_sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),steps=len(rows),first_loss=rows[0]['loss'],last_loss=rows[-1]['loss'],replay_and_reload_exact=True,shape=list(a.shape),causal_checks=len(check['checks']),stateless=True)))
