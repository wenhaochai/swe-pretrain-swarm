"""Exercise the complete CLI on independent CPU ranks; no launcher peer cancellation."""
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

repo, archive, data = map(lambda x: Path(x).resolve(), sys.argv[1:])
here = Path(__file__).resolve().parent


def pinned(revpath):
    return subprocess.check_output(['git', '-C', str(repo), 'show', revpath])


fixture_code = pinned('2ed06198:sr-56/fasttag-late-meta/check.py')
assert hashlib.sha256(fixture_code).hexdigest() == 'b7b681d3a2a23be2a0927a0b8ae67dd64eacc9b92f2f1e52f95e524c96dbba7b'
fixture = {}
exec(compile(fixture_code.split(b'torch.set_num_threads(1);')[0], 'fixture', 'exec'), fixture)


def prepare(src):
    fixture['ns']['export'](archive, 1, src)
    pins = pinned('0dc0ca2f6:sr-56/fasttag-guard-stack/pins.txt').decode().splitlines()
    for pin in pins:
        rev, path = pin.split()
        subprocess.run(['git', 'apply', '-'], cwd=src, input=pinned(rev + ':' + path), check=True)
    trainer = src/'train.py'
    assert hashlib.sha256(trainer.read_bytes()).hexdigest() == 'dca956403016dda726f9e6b7d66d070e17588c9d2649128947d9999b24c23982'
    subprocess.run(['git', 'apply', str(here/'train.patch')], cwd=src, check=True)
    digest = hashlib.sha256(trainer.read_bytes()).hexdigest()
    s = trainer.read_text()
    # All probes below are private test edits, not part of the production patch.
    edits = {
        '        time.sleep(0.04)\n    raise RuntimeError("Timed out waiting for rank-0 pre-CUDA':
            '        print("[stale ignored]", flush=True)\n        time.sleep(0.04)\n    raise RuntimeError("Timed out waiting for rank-0 pre-CUDA',
        '            os.makedirs(args.out, exist_ok=True)\n            result =':
            '            if os.environ["CASE"] == "startup": raise OSError("injected startup")\n            os.makedirs(args.out, exist_ok=True)\n            result =',
        '                self._proc = subprocess.Popen(':
            '                print("[tsv]", self._tmp_path, flush=True)\n                if os.environ["CASE"] == "scanner": raise OSError("injected scanner")\n                self._proc = subprocess.Popen(',
        '        resources.callback(meta_scanner.close)':
            '        resources.callback(meta_scanner.close)\n        print("[scanner pid]", meta_scanner._proc.pid, flush=True)',
        '        resources.callback(_cleanup_retok_dir, tmp_dir, rank)':
            '        resources.callback(_cleanup_retok_dir, tmp_dir, rank)\n        print("[retok]", tmp_dir, flush=True)',
        '    toks = np.memmap(os.path.join(tmp_dir, "merged.u16"), dtype=np.uint16, mode="r", shape=(total_toks,))':
            '    if rank == 0 and os.environ["CASE"] == "mapping": raise OSError("injected mapping")\n'
            '    toks = np.memmap(os.path.join(tmp_dir, "merged.u16"), dtype=np.uint16, mode="r", shape=(total_toks,))',
        '        os.replace(tmp, path)':
            '        print("[publishing]", packet["status"], flush=True)\n        if packet["status"] == "ready" and os.environ["CASE"] == "publish": raise OSError("injected publish")\n        os.replace(tmp, path)',
        '            if torch.cuda.is_available():':
            '            print("[device setup]", flush=True)\n            if torch.cuda.is_available():',
        '                os.unlink(os.path.join(args.out, "_setup_ready.json"))':
            '                if os.environ["CASE"] == "unlink": raise PermissionError("injected optional unlink")\n'
            '                os.unlink(os.path.join(args.out, "_setup_ready.json"))',
        'dist.init_process_group("gloo")':
            'dist.init_process_group("gloo", init_method="file://"+os.environ["STORE"], rank=rank, world_size=world)',
    }
    for old, new in edits.items():
        assert s.count(old) == 1, old
        s = s.replace(old, new)
    trainer.write_text(s)
    return digest


def run(case, root, src, ds, env):
    out = root/case
    out.mkdir()
    packet_file = out/'_setup_ready.json'
    token = [f'guard-{case}', '2']
    trains = case in ('clean', 'unlink')
    wrong_run = trains or case == 'scanner'
    stale = [token[0]+'-old', token[1]] if wrong_run else [token[0], '1']
    # Fresh by the old time-only rule; wrong in exactly one token component.
    packet_file.write_text(json.dumps(dict(status='failed' if wrong_run else 'ready', error='stale',
                                           ts=time.time()+60, token=stale)))
    paths = [out/f'rank{i}.log' for i in range(2)]
    cmd = [sys.executable, '-IB', str(src/'train.py'), '--data', str(ds), '--out', str(out), '--seed', '56',
           *fixture['ns']['FLAGS'], '--ptr_enable', '1', '--ptr_steps', '1', '--ptr_force_save', '1']
    store = root/f'store-{case}'
    ps = {}

    def launch(i):
        e = dict(env, RANK=str(i), LOCAL_RANK=str(i), STORE=str(store), CASE=case,
                 TORCHELASTIC_RUN_ID=token[0], TORCHELASTIC_RESTART_COUNT=token[1])
        with paths[i].open('w') as log:
            ps[i] = subprocess.Popen(cmd, cwd=root, env=e, stdout=log, stderr=subprocess.STDOUT)

    try:
        launch(1)
        deadline = time.monotonic()+120  # allow a cold torch import before the measured handoff
        while '[stale ignored]' not in paths[1].read_text():
            if ps[1].poll() is not None or time.monotonic() > deadline:
                raise RuntimeError(case+': follower did not poll stale packet: '+paths[1].read_text()[-3000:])
            time.sleep(.02)
        start = time.monotonic()
        launch(0)
        # Wait independently for follower first, including rank-0 import and setup time.
        deadline = start + (180 if trains else 30)
        ps[1].wait(timeout=deadline-time.monotonic())
        elapsed = time.monotonic()-start
        ps[0].wait(timeout=max(.01, deadline-time.monotonic()))
    finally:
        for p in ps.values():
            if p.poll() is None:
                p.kill()
                p.wait()
    codes = [ps[i].returncode for i in range(2)]
    logs = [p.read_text() for p in paths]
    if codes != ([0, 0] if trains else [1, 1]):
        raise RuntimeError(str(codes)+'\n'+'\n'.join(s[-4000:] for s in logs))
    assert not list(out.glob('.setup-ready-*'))
    resources = {}
    for tag in ('tsv', 'retok', 'scanner pid'):
        values = [s.split('] ', 1)[1] for s in logs[0].splitlines() if s.startswith(f'[{tag}] ')]
        for v in values:
            assert not (Path('/proc')/v if tag == 'scanner pid' else Path(v)).exists(), tag
        resources[tag] = len(values)
    assert list(resources.values()) == {'clean':[1,1,1], 'startup':[0,0,0], 'scanner':[1,0,0], 'publish':[1,1,1], 'mapping':[1,1,1], 'unlink':[1,1,1]}[case]
    result = dict(case=case, exits=codes, stale_rejected='run_id' if wrong_run else 'restart_count',
                  reclaimed=resources, follower_exit_s_from_producer_launch=round(elapsed, 3))
    if trains:
        assert all('[device setup]' in s for s in logs) and '[done]' in logs[0] and '[publishing] ready' in logs[0]
        assert 'Traceback' not in logs[1]
        if case == 'unlink':
            assert logs[0].count('Traceback') == 1 and 'PermissionError: injected optional unlink' in logs[0]
            packet = json.loads(packet_file.read_text())
            assert packet['status'] == 'ready' and packet['token'] == token
            result.update(optional_unlink_traceback=True, ready_retained=True)
        else:
            assert 'Traceback' not in logs[0] and not packet_file.exists()
        summary = json.loads((out/'config.json').read_text())['train_summary']
        stages = [s['steps'] for s in summary['stages']]
        assert stages == [2,3,1] and summary['total_tokens'] == 7168 and summary['pointer']['saved']
        model = torch.load(out/'model.pt', map_location='cpu', weights_only=True)
        assert all(torch.isfinite(v).all() for v in model.values())
        result.update(stage_steps=stages, padded_positions=7168, finite_model_tensors=len(model), pointer_saved=True)
    else:
        error = f'rank-0 pre-CUDA setup failed: OSError: injected {case}'
        packet = json.loads(packet_file.read_text())
        assert packet['token'] == token and packet['status'] == 'failed' and packet['error'] == error
        tb = packet['traceback']
        assert tb.startswith('Traceback') and tb.rstrip().endswith('OSError: injected '+case)
        assert logs[0].index(tb) < logs[0].index('[publishing] failed')
        assert all(s.rstrip().endswith('RuntimeError: '+error) and '[device setup]' not in s for s in logs)
        assert ('[publishing] ready' in logs[0]) == (case == 'publish')
        assert not store.exists() and not (out/'config.json').exists()
        result.update(error=error, before_device_setup=True, traceback_before_publish=True)
    return result


os.sched_setaffinity(0, sorted(os.sched_getaffinity(0))[-4:])
torch.set_num_threads(1)
with tempfile.TemporaryDirectory() as tmp:
    root = Path(tmp)
    src, ds = root/'source', root/'fixture'
    digest = prepare(src)
    rows = fixture['fixture'](ds)
    with gzip.open(ds/'train/sessions.jsonl.gz', 'wt') as f:
        for row in rows:
            f.write(json.dumps(row)+'\n')
    env = dict(os.environ, TMPDIR='/tmp', NANOTB_ROOT='/task', NANOTB_TOKENIZER=str(ds/'tokenizer.json'),
               CUDA_VISIBLE_DEVICES='', WORLD_SIZE='2', GLOO_SOCKET_IFNAME='lo', OMP_NUM_THREADS='1',
               MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', RAYON_NUM_THREADS='1', TOKENIZERS_PARALLELISM='false')
    results = [run(case, root, src, ds, env) for case in ('startup', 'scanner', 'mapping', 'publish', 'clean', 'unlink')]
    print(json.dumps(dict(train_sha256=digest, cases=results), indent=2))
