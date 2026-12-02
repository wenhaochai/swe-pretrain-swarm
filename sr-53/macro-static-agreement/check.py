"""Exercise the archived trainer with independent ranks; test hooks are not packaged."""
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time

if sys.argv[1] == 'rank':
    recipe, fault = sys.argv[2:4]
    sys.path.insert(0, recipe)
    import train
    if os.environ['RANK'] == '0' and fault == 'plan':
        def fail(*args, **kwargs):
            raise ValueError('injected initial plan')
        train.compute_selection_plan = fail
    if os.environ['RANK'] == '0' and fault == 'save':
        original = json.dump
        def fail_config(obj, f, *args, **kwargs):
            if isinstance(obj, dict) and 'train_summary' in obj:
                f.write('{')
                raise OSError('injected config write')
            return original(obj, f, *args, **kwargs)
        json.dump = fail_config
    sys.argv = ['train.py', *sys.argv[4:]]
    train.main()
else:
    recipe, fixture, work = map(Path, sys.argv[1:]); work.mkdir(exist_ok=False)
    flags = '--seed 5397 --max_steps 6 --batch 2 --seq_len 512 --hidden 64 --layers 2 --mlp_dim 128 --heads 2 --kv_heads 2 --head_dim 32 --target_vocab 1024 --tok_fit_docs 12 --tok_fit_slice_toks 256 --tok_fit_max_mb 4 --compile 0 --ce_chunk 256 --log_every 1 --ema_enable 1 --ctx_warmup 2 --orphan_prefix 64'.split()
    for fault, msg in [('clean', None), ('plan', 'initial sampling plan failed: ValueError'), ('save', 'final checkpoint failed: OSError')]:
        with socket.socket() as sock:
            sock.bind(('127.0.0.1', 0)); port = str(sock.getsockname()[1])
        out = work/fault; out.mkdir(); children = []
        try:
            for rank in range(2):
                env = dict(os.environ, RANK=str(rank), LOCAL_RANK=str(rank), WORLD_SIZE='2', MASTER_ADDR='127.0.0.1', MASTER_PORT=port, GLOO_SOCKET_IFNAME='lo', CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1', NANOTB_MODE='speedrun', RAYON_NUM_THREADS='1', TOKENIZERS_PARALLELISM='false', TMPDIR='/tmp')
                with (out/f'rank{rank}.log').open('w') as log:
                    children.append(subprocess.Popen([sys.executable, '-IB', __file__, 'rank', str(recipe.resolve()), fault, '--data', str(fixture.resolve()), '--out', str(out.resolve()), *flags], stdout=log, stderr=subprocess.STDOUT, env=env))
            deadline = time.monotonic()+180
            codes = [p.wait(timeout=max(.01, deadline-time.monotonic())) for p in children]
        finally:
            for p in children:
                if p.poll() is None: p.kill(); p.wait()
        logs = [(out/f'rank{r}.log').read_text() for r in range(2)]
        if msg:
            assert codes == [1,1] and all(msg in s for s in logs), (codes, logs)
            assert ('injected initial plan' if fault=='plan' else 'injected config write') in logs[0]
            assert not (out/'config.json').exists() and not list(out.glob('.config-*'))
            assert (out/'model.pt').exists() == (fault=='save')
            assert '[done]' not in logs[0]
        else:
            assert codes == [0,0] and '[done]' in logs[0], (codes, logs)
            assert json.loads((out/'config.json').read_text())['train_summary']['steps']==6
        print(json.dumps(dict(arm=fault,rank_exit=codes,shared_error=msg)), flush=True)
