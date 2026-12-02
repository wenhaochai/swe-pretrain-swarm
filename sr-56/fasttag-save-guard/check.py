"""Final trainer checkpoint protocol, two separately supervised CPU/Gloo ranks."""
import gzip
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tempfile
import time

import torch

repo, archive, data = (Path(x).resolve() for x in sys.argv[1:])
here = Path(__file__).resolve().parent
fixture_source = subprocess.check_output(['git', '-C', str(repo), 'show',
    '2ed061985580c6c60058f756ba516f414f057ce4:sr-56/fasttag-late-meta/check.py'])
assert hashlib.sha256(fixture_source).hexdigest() == 'b7b681d3a2a23be2a0927a0b8ae67dd64eacc9b92f2f1e52f95e524c96dbba7b'
fixture = {}
exec(compile(fixture_source.split(b'torch.set_num_threads(1);')[0], 'late_meta_fixture', 'exec'), fixture)
clock_sha = 'c50fd98c8def86fa3a8ad0754ab8a06f60ac19368349851fb419dc6eb3d4fd25'
assert hashlib.sha256(Path('/task/nanotb/clock.py').read_bytes()).hexdigest() == clock_sha


def build(root):
    # Allowlisted extraction into a fresh directory; modify only a separate build copy.
    frozen = root/'frozen'
    fixture['ns']['export'](archive, 1, frozen)
    src = root/'build'
    shutil.copytree(frozen, src)
    p = src/'train.py'
    parent = root/'parent'
    for guard in ('handoff', 'plan', 'save'):
        subprocess.run(['git', 'apply', str(here.parent/f'fasttag-{guard}-guard/train.patch')], cwd=src, check=True)
        if guard == 'plan':
            assert hashlib.sha256(p.read_bytes()).hexdigest() == '6add3bcd0db809464ac608ef6f44821666c20dc6a2a474558c6e75eabafc6bc1'
            shutil.copytree(src, parent)
    assert hashlib.sha256(p.read_bytes()).hexdigest() == '02db21917145b9bf204a51f82a11361db747bf1798572074a53daac41fdbb97c'
    s = p.read_text()
    # Mutate only the test copies. Both arms use the same rendezvous and injected fault.
    for old, new in [
        ('            status = [save_error]', '            if rank == 0: print("[save_send]", save_error, flush=True)\n            status = [save_error]'),
        ('            save_error = status[0]', '            save_error = status[0]\n            print("[save_received]", rank, save_error, flush=True)'),
        ('            dist.barrier()\n        if rank == 0:\n            print(\n                f"[done]', '''            print("[barrier_enter]", rank, flush=True)
            dist.barrier()
            print("[barrier_return]", rank, flush=True)
        if rank == 0:
            print(
                f"[done]'''),
    ]:
        assert s.count(old) == 1
        s = s.replace(old, new)
    p.write_text(s)
    for trainer in (p, parent/'train.py'):
        s = trainer.read_text(); old = 'dist.init_process_group("gloo")'; assert s.count(old) == 1
        s = s.replace(old, 'dist.init_process_group("gloo", init_method="file://" + os.environ["PROBE_STORE"], rank=rank, world_size=world)')
        dump = 'json.dump(cfg_out, f, indent=2)'
        assert s.count(dump) == 1
        indent = ' ' * (20 if trainer == p else 16)
        s = s.replace(dump, ('\n' + indent).join(['if os.environ["PROBE_FAIL"] == "1":',
            '''    f.write('{"model":'); f.flush()''', '    raise OSError("probe: config write after partial JSON")', dump]))
        if trainer != p:
            barrier = '            try:\n                dist.barrier()\n            except Exception:\n                pass'
            assert s.count(barrier) == 1
            s = s.replace(barrier, barrier.replace('                dist.barrier()',
                '                print("[barrier_enter]", rank, flush=True)\n                dist.barrier()\n                print("[barrier_return]", rank, flush=True)').replace('                pass', '                print("[barrier_ignored]", rank, flush=True)'))
        trainer.write_text(s)
    return parent, src


def run(root, src, ds, fail):
    parent = src.name == 'parent'
    case = 'parent_late_config_failure' if parent else ('late_config_failure' if fail else 'valid')
    out = root/case
    cmd = [sys.executable, '-IB', str(src/'train.py'), '--data', str(ds), '--out', str(out), '--seed', '56', *fixture['ns']['FLAGS']]
    env = dict(os.environ, TMPDIR='/tmp', NANOTB_ROOT='/task', NANOTB_TOKENIZER=str(ds/'tokenizer.json'),
               CUDA_VISIBLE_DEVICES='', WORLD_SIZE='2', GLOO_SOCKET_IFNAME='lo', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1',
               OPENBLAS_NUM_THREADS='1', RAYON_NUM_THREADS='1', TOKENIZERS_PARALLELISM='false',
               PROBE_STORE=str(root/f'store-{case}'), PROBE_FAIL=str(int(fail)))
    ps, paths = [], []
    try:
        deadline = time.monotonic() + 480
        for rank in (0, 1):
            path = root/f'{case}-{rank}.log'; paths.append(path)
            with path.open('w') as log:
                ps.append(subprocess.Popen(cmd, cwd=root, env=dict(env, RANK=str(rank), LOCAL_RANK=str(rank)),
                                           stdout=log, stderr=subprocess.STDOUT, start_new_session=True))
        for p in ps:
            p.wait(timeout=max(.01, deadline - time.monotonic()))
    finally:
        for p in ps:
            if p.poll() is None:
                os.killpg(p.pid, signal.SIGKILL); p.wait()
    logs = [p.read_text() for p in paths]
    codes = [p.returncode for p in ps]
    status = 'OSError' if fail else 'None'
    for i, log in enumerate(logs):
        if parent: continue
        received = f'[save_received] {i} {status}'
        if received not in log:
            raise RuntimeError(f'{case}, rank {i}, exit {codes[i]}:\n{log[-5000:]}')
        if fail:
            assert log.index(received) < log.index('RuntimeError: final checkpoint failed: OSError')
            assert '[barrier_enter]' not in log and '[barrier_return]' not in log
        else:
            assert log.index(received) < log.index(f'[barrier_enter] {i}') < log.index(f'[barrier_return] {i}')
            assert 'Traceback' not in log
    done = [log.count('[done] steps=') for log in logs]
    config = out/'config.json'
    assert not list(out.glob('.config-*'))
    if parent:
        assert codes == [1, 0] and done == [0, 0]
        assert 'OSError: probe: config write after partial JSON' in logs[0]
        assert config.read_text() == '{"model":'
        assert '[barrier_enter] 1' in logs[1] and '[barrier_ignored] 1' in logs[1]
    elif fail:
        assert logs[0].index('Traceback (most recent call last):') < logs[0].index('OSError: probe: config write after partial JSON') < logs[0].index('[save_send] OSError')
        assert codes == [1, 1] and done == [0, 0] and not config.exists()
    else:
        assert logs[0].index('[barrier_return] 0') < logs[0].index('[done] steps=6')
        assert codes == [0, 0] and done == [1, 0]
    tok = json.loads((out/'custom_tok.json').read_text()); assert tok['type'] == 'copy_tiktok' and tok['tokens_b64']
    weights = torch.load(out/'model.pt', map_location='cpu', weights_only=True)
    fisher = torch.load(out/'head_fisher.pt', map_location='cpu', weights_only=True)
    assert len(weights) == 110 and all(torch.isfinite(t).all() for t in weights.values())
    assert fisher.numel() and torch.isfinite(fisher).all()
    clock = [json.loads(line) for line in (out/'clock.jsonl').read_text().splitlines()]
    assert clock[0]['clock_sha256'] == clock_sha and clock[0]['world_size'] == 2 and clock[-1]['step'] == 6
    row = dict(case=case, received=None if parent else [status, status], exit_codes=codes, final_barrier_returned=['[barrier_return]' in log for log in logs],
               final_barrier_entered=['[barrier_enter]' in log for log in logs],
               config_state='truncated' if parent else ('absent' if fail else 'complete'), done_receipts=done, files=sorted(p.name for p in out.iterdir() if p.is_file()),
               finite_model_tensors=len(weights), finite_fisher=True, clock_steps=clock[-1]['step'])
    if not fail:
        summary = json.loads(config.read_text())['train_summary']
        row['stages'] = [s['steps'] for s in summary['stages']]; row['tokens'] = summary['total_tokens']
        assert row['stages'] == [2, 3, 1] and row['tokens'] == 7168 and summary['steps'] == 6
        assert abs(summary['clock_s'] - clock[-1]['total']) <= .000501
    print('checked', case, file=sys.stderr, flush=True)
    return row


os.sched_setaffinity(0, sorted(os.sched_getaffinity(0))[:4]); torch.set_num_threads(1)
with tempfile.TemporaryDirectory(dir='/tmp') as tmp:
    root = Path(tmp); parent, src = build(root); ds = root/'fixture'
    meta = fixture['fixture'](ds)
    with gzip.open(ds/'train/sessions.jsonl.gz', 'wt') as f:
        for r in meta: f.write(json.dumps(r) + '\n')
    print(json.dumps([run(root, arm, ds, fail) for arm, fail in ((parent, True), (src, True), (src, False))], indent=2))
