"""Two independent CPU/Gloo ranks exercise the existing FP.fit checkpoint boundary."""
from datetime import timedelta
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile
import time
from types import SimpleNamespace

import numpy as np
import torch
import torch.distributed as dist

HERE = Path(__file__).resolve().parent
ARCHIVE_SHA = '3f7e088136096859e694f4d784d4ec7e09dd4b6eecc423d9e3e789520df95db0'
MODULES = {'fit_pointer.py', 'model.py', 'pointer.py', 'triton_kernels.py'}


def export(archive, src):
    # Copy only required, pinned source bytes, never archive paths or metadata.
    src.mkdir()
    with archive.open('rb') as f:
        assert hashlib.sha256(f.read()).hexdigest() == ARCHIVE_SHA
        f.seek(0)
        with tarfile.open(fileobj=f, mode='r:gz') as tar:
            for name in sorted(MODULES):
                m = tar.getmember(name)
                assert m.isfile() and 0 < m.size < 256_000
                with (src/name).open('xb') as dst:
                    dst.write(tar.extractfile(m).read())
    subprocess.run(['git', '-C', str(src), 'apply', str(HERE/'fit_pointer.patch')], check=True)

    # Replay-only marker directly before the real outcome broadcast.
    path = src/'fit_pointer.py'
    text = path.read_text()
    send = '        dist.broadcast(outcome, src=0)'
    assert text.count(send) == 1
    path.write_text(text.replace(send, '        if rank == 0: print("[pointer_send]", int(outcome.item()), flush=True)\n' + send))


def worker(src, root, case, rank):
    sys.path.append(str(src))  # isolated, allowlisted source only
    import fit_pointer as FP
    assert Path(FP.__file__).parent == src
    torch.set_num_threads(1)
    torch.manual_seed(56)
    dist.init_process_group('gloo', init_method=(root/f'store-{case}').as_uri(),
                            rank=rank, world_size=2, timeout=timedelta(seconds=45))
    try:
        cfg = dict(FP.M.CONFIG, vocab=64, hidden=32, mlp_dim=64, heads=2, kv_heads=2,
                   layers=2, head_dim=16, rope_dim=8, seq_len=32, bos_id=0, eos_id=1, eot_id=4)
        model = FP.M.MHGAU(cfg).eval()
        tok = SimpleNamespace(vocab_size=64, eos_id=1, pb_lens=np.ones(64, dtype=np.int64),
                              token_to_id={'<tool_call>':2, '</tool_call>':3, '<|eot_id|>':4}.get)
        docs = np.array([[0,2,10+i,11,10+i,11,12,3,4,1] for i in range(4)])
        cats = np.tile([0,0,6,7,6,7,6,0,0,0], 4)
        offs = np.array([(10*i,10*i+10) for i in range(4)])
        out = root/case  # failure fixture deliberately lacks this directory
        head, info = FP.fit(model, tok, docs.ravel(), cats, offs, SimpleNamespace(canon_lut=np.arange(64)),
                            rank, 2, 56, [0,1], [2,3], str(out), n_steps=1, force_save=True)
        assert case == 'clean' and info['saved'] is True and info['val_bytes'] == 10
        state = torch.load(out/'pointer.pt', map_location='cpu', weights_only=True)
        live = head.state_dict()
        assert state and live.keys() == state.keys()
        assert all(torch.equal(t, live[k]) and torch.isfinite(t).all() for k,t in state.items())
        print('VERIFIED', json.dumps(dict(rank=rank, saved=info['saved'], tensors=len(state),
                                          parameters=len(list(head.parameters())))), flush=True)
    finally:
        dist.destroy_process_group()


def run_case(src, root, case):
    if case == 'clean':
        (root/case).mkdir()
    env = dict(os.environ, TMPDIR='/tmp', CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='1',
               MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', GLOO_SOCKET_IFNAME='lo',
               NANOTB_TRITON_CPU='0', NANOTB_CPU_BF16_TEST='0')
    ps, paths = [], []
    try:
        for rank in range(2):
            paths.append(root/f'{case}-{rank}.log')
            with paths[-1].open('w') as log:
                ps.append(subprocess.Popen([sys.executable, '-IB', __file__, 'worker', str(src),
                                            str(root), case, str(rank)], cwd='/', env=env,
                                           stdout=log, stderr=subprocess.STDOUT))
        deadline = time.monotonic() + 120
        for p in ps:
            p.wait(timeout=max(.01, deadline-time.monotonic()))
    finally:
        for p in ps:
            if p.poll() is None:
                p.kill(); p.wait()
    logs = [p.read_text() for p in paths]
    codes = [p.returncode for p in ps]
    row = dict(case=case, exit_codes=codes)
    if case == 'clean':
        assert codes == [0,0], logs
        assert 'saved=True' in logs[0] and '[pointer] fit_steps=' not in logs[1]
        assert [p.name for p in (root/case).iterdir()] == ['pointer.pt']
        row['verified'] = [json.loads(next(line.removeprefix('VERIFIED ') for line in log.splitlines()
                                           if line.startswith('VERIFIED '))) for log in logs]
    else:
        err = 'RuntimeError: rank 0 pointer save/log failed'
        assert codes == [1,1] and all(log.rstrip().endswith(err) for log in logs), logs
        log = logs[0]
        assert (log.index('Traceback (most recent call last):')
                < log.index('torch.save(head.state_dict()')
                < log.index(f'Parent directory {root/case} does not exist')
                < log.index('[pointer_send] -1') < log.index(err)), log
        row['rank0_traceback_before_failed_broadcast'] = True
        assert all('saved=True' not in log and 'VERIFIED ' not in log for log in logs)
        assert not (root/case/'pointer.pt').exists()
        row.update(error_both=err, saved_true_reports=0, pointer_file=False)
    return row


if __name__ == '__main__':
    if sys.argv[1] == 'worker':
        worker(Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4], int(sys.argv[5]))
    else:
        with tempfile.TemporaryDirectory(dir='/tmp') as tmp:
            root = Path(tmp); src = root/'src'
            export(Path(sys.argv[1]), src)
            print(json.dumps([run_case(src, root, c) for c in ('clean','injected')], indent=2))
