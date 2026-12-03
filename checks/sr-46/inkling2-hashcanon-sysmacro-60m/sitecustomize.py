"""Data-access tripwire for Python fixture subprocesses (enabled by run_fixture.py)."""
import atexit
import os
import sys

if os.environ.get('HASHCANON_FIXTURE_ROOT'):
    root = os.environ['HASHCANON_FIXTURE_ROOT']
    hits = []

    def guard(event, args):
        if event not in ('open', 'os.listdir', 'os.scandir') or not args or not isinstance(args[0], (str, bytes)):
            return
        path = os.path.abspath(os.fsdecode(args[0]))
        for forbidden in ('/data', os.path.join(root, 'data', 'dev')):
            if path == forbidden or path.startswith(forbidden + '/'):
                hits.append(path)
                raise PermissionError('forbidden fixture read: ' + path)

    sys.addaudithook(guard)
    # The judge exposes score rank as a worker argument; torchrun uses RANK.
    if sys.argv[0].endswith('/train.py') or '--worker' in sys.argv:
        worker = '--worker' in sys.argv
        rank = sys.argv[sys.argv.index('--rank') + 1] if worker else os.environ['RANK']
        def report():
            import torch
            print(f'[audit] rank={rank} cuda={int(torch.cuda.is_available())} data_hits={len(hits)}', flush=True)
        atexit.register(report)
