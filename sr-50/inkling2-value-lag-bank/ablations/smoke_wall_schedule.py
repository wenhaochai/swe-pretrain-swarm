"""Two-rank CPU smoke using a small train-only data fixture (argument: its data directory)."""
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import time

recipe = Path(__file__).resolve().parents[1] / 'recipe'


def worker():
    sys.path.insert(0, str(recipe))
    import train as T
    fetch = T.StageLoader.next

    def delayed(self, device):
        # Real input delay outside the official optimizer clock, on rank zero only.
        if T.clock.steps() > 0 and int(os.environ['RANK']) == 0:
            time.sleep(0.6)
        return fetch(self, device)

    # clock.steps() initializes the clock: skip the probe entirely until clock.init
    # after warmup, so this test does not perturb the trainer's setup protocol.
    def next_batch(self, device):
        return fetch(self, device) if T.clock._S is None else delayed(self, device)

    T.StageLoader.next = next_batch
    T.main()


def main(data):
    root = Path(tempfile.mkdtemp(prefix='sr50-wall-clock-'))
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1',
               NANOTB_MODE='speedrun', GLOO_SOCKET_IFNAME='lo')
    args = ('--hidden 32 --heads 2 --head_dim 16 --kv_heads 1 --mlp_dim 96 --d_rel 4 '
            '--rel_extent 16 --sliding_window 16 --seq_len 64 --batch 2 --compile 0 '
            '--target_vocab 1024 --tok_fit_docs 24 --tok_fit_slice_toks 512 --val_docs 0 '
            '--seen_eval_docs 0 --target_train_wall 30 --use_extra_dsir 0 --log_every 4').split()
    for name, steps in [('loop_wall', 0), ('train_clock', 3)]:
        out = root / name
        with socket.socket() as sock:
            sock.bind(('127.0.0.1', 0))
            port = sock.getsockname()[1]
        cmd = [sys.executable, '-m', 'torch.distributed.run', '--master-addr=127.0.0.1',
               f'--master-port={port}', '--nproc_per_node=2', __file__, 'worker',
               '--data', data, '--out', str(out), '--eval_milestones', '', '--max_steps', str(steps), *args]
        with (root / f'{name}.log').open('x') as log:
            print(f'{name}: {log.name}', flush=True)
            subprocess.run(cmd, check=True, env=env, stdout=log, stderr=subprocess.STDOUT, timeout=180)
        s = json.loads((out / 'config.json').read_text())['train_summary']
        assert s['schedule_basis'] == name
        if steps:
            assert s['steps'] == steps and abs(s['schedule_elapsed_s'] - s['clock_s']) < 0.01, s
        else:
            assert 2 <= s['steps'] <= 25 and s['schedule_elapsed_s'] >= s['clock_s'] + 0.5 * (s['steps'] - 1), s
            assert s['schedule_elapsed_s'] >= 8.0, s
        print({k:s[k] for k in ('steps', 'schedule_basis', 'schedule_elapsed_s', 'clock_s')}, flush=True)


if __name__ == '__main__':
    if sys.argv[1] == 'worker':
        del sys.argv[1]
        worker()
    else:
        main(sys.argv[1])
