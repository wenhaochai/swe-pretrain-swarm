"""Run with python3 -I. No external calls or writes to the actual launch directory."""
from pathlib import Path
import runpy
import shutil
import sys
import tempfile

s = runpy.run_path(str(Path(__file__).with_name('slot.py')))
with tempfile.TemporaryDirectory(dir='/tmp') as d:
    root = Path(d); create = s['create']; sha = s['SHA']
    create(root/'sr50-18-launch-intent.json', {'sha256': s['PREV']})
    create(root/'sr50-18-launch-receipt.json', {'job': 2})
    archive = root/'sr50-16-dsir-fourier.tar.gz'
    state = 'queued'; calls = []
    def call(*args):
        calls.append(args)
        if args[0] == 'status':
            return {'kind': 'status', 'job': args[1], 'state': state, 'returned': {'ok': state == 'completed'}}
        assert args == ('call', 'train', archive)
        return {'kind': 'call', 'job': 3}
    tick = lambda: s['tick'](root, call)
    for state in ('queued', 'running', 'unknown'):
        assert tick()['state'] == state
    state = 'failed'; assert 'hold' in tick(); assert s['read'](root/'sr50-job2-terminal.json')['state']=='failed'
    (root/'sr50-job2-terminal.json').unlink()  # A separate successful predecessor fixture.
    state = 'completed'; assert 'hold' in tick()
    create(root/'sr50-16-smoke-approved.json', {'passed_archive': sha}); archive.write_bytes(b'invalid')
    try: tick(); raise AssertionError('digest accepted')
    except ValueError: pass
    intent = root/'sr50-16-launch-intent.json'; assert not intent.exists()
    create(intent, {'predecessor': 2});
    try: tick(); raise AssertionError('ambiguous intent accepted')
    except RuntimeError: pass
    intent.unlink(); shutil.copyfile(sys.argv[1], archive)
    assert tick()['job'] == 3; assert tick()['job'] == 3
    assert [c for c in calls if c[0]=='call'] == [('call', 'train', archive)] and calls[-1] == ('status', 3)
    print('PASS: queued/running/unknown, failed, missing smoke, bad hash, ambiguous intent, one submission, receipt-only polling')
