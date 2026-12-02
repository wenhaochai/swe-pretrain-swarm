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
    if fault != 'clean' and os.environ['RANK'] == '0':
        original = train.clock.total
        def faulty_clock():
            if sys._getframe(1).f_code is train._sync_clock_total.__code__:
                if fault == 'stage':
                    step = train.clock.steps()
                    if step <= 4: return 10.0 * step
                    assert step == 5 and not sys._getframe(2).f_locals['near_boundary']
                    raise OSError('injected stage confirmation read')
                if fault == 'nan': return float('nan')
                raise OSError('injected scheduler clock failure')
            return original()
        train.clock.total = faulty_clock
        if fault == 'reporter':
            def broken_reporter(*args, **kwargs):
                print('injected reporter failure', flush=True)
                raise BrokenPipeError('diagnostic stream closed')
            train.traceback.print_exc = broken_reporter
    sys.argv = ['train.py', *sys.argv[4:]]
    train.main()
else:
    recipe, fixture, baseline, work = map(Path, sys.argv[1:5]); work.mkdir(exist_ok=False)
    flags = '--seed 5397 --max_steps 6 --batch 2 --seq_len 512 --hidden 64 --layers 2 --mlp_dim 128 --heads 2 --kv_heads 2 --head_dim 32 --target_vocab 1024 --tok_fit_docs 12 --tok_fit_slice_toks 256 --tok_fit_max_mb 4 --compile 0 --ce_chunk 256 --log_every 1 --ema_enable 1 --ema_start 0 --ctx_warmup 2 --orphan_prefix 64'.split()
    for fault in (sys.argv[5:] or ('clean', 'clock', 'nan', 'reporter', 'stage')):
        assert fault in ('clean', 'clock', 'nan', 'reporter', 'stage')
        extra = '--max_steps 0 --target_train_wall 0 --stage1_end 0.45'.split() if fault == 'stage' else []
        msg = None if fault == 'clean' else 'training clock total unavailable'
        with socket.socket() as sock:
            sock.bind(('127.0.0.1', 0)); port = str(sock.getsockname()[1])
        out = work/fault; out.mkdir(); children = []
        try:
            for rank in range(2):
                env = dict(os.environ, RANK=str(rank), LOCAL_RANK=str(rank), WORLD_SIZE='2', MASTER_ADDR='127.0.0.1', MASTER_PORT=port, GLOO_SOCKET_IFNAME='lo', CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1', NANOTB_MODE='speedrun', RAYON_NUM_THREADS='1', TOKENIZERS_PARALLELISM='false', TMPDIR='/tmp')
                if fault == 'stage': env['NANOTB_TRAIN_SECONDS'] = '104'
                with (out/f'rank{rank}.log').open('w') as log:
                    children.append(subprocess.Popen([sys.executable, '-IB', __file__, 'rank', str(recipe.resolve()), fault, '--data', str(fixture.resolve()), '--out', str(out.resolve()), *flags, *extra], stdout=log, stderr=subprocess.STDOUT, env=env))
            deadline = time.monotonic()+180
            codes = [p.wait(timeout=max(.01, deadline-time.monotonic())) for p in children]
        finally:
            for p in children:
                if p.poll() is None: p.kill(); p.wait()
        logs = [(out/f'rank{r}.log').read_text() for r in range(2)]
        if msg:
            assert codes == [1,1] and all(msg in s for s in logs), (codes, logs)
            assert {'stage':'OSError: injected stage confirmation read', 'clock':'OSError: injected scheduler clock failure', 'nan':'ValueError: invalid training clock total', 'reporter':'injected reporter failure'}[fault] in logs[0]
            assert not (out/'config.json').exists() and not (out/'model.pt').exists()
            assert '[done]' not in logs[0]
        else:
            assert codes == [0,0] and '[done]' in logs[0], (codes, logs)
            assert json.loads((out/'config.json').read_text())['train_summary']['steps']==6
            import torch
            a,b=[torch.load(d/'model.pt',weights_only=True,map_location='cpu') for d in (baseline,out)]
            assert a.keys()==b.keys() and all(torch.equal(a[k],b[k]) for k in a)
            assert (baseline/'custom_tok.json').read_bytes()==(out/'custom_tok.json').read_bytes()
            u,v=[json.loads((d/'config.json').read_text())['train_summary'] for d in (baseline,out)]
            assert u['ema']['val_bytes'] > 0 and all(u['ema'][k]==v['ema'][k] for k in u['ema'] if k!='eval_s')
            print('matched tensors:', len(a), 'ema:',v['ema'],flush=True)
        print(json.dumps(dict(arm=fault,rank_exit=codes,shared_error=msg)), flush=True)
