"""One guarded poll. A terminal predecessor plus a passed trainer smoke permits one launch."""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess

SHA = '2440ac51d6d795bb1711b0d97eb841d0d6a77762de88b15799850009b8426d59'
PREV = '89b2b9ec40b75f43cbf6c621467b9cc54f0d0cfca155ecc592a70a6007b69339'


def read(p):
    return json.loads(p.read_text())


def create(p, obj):
    with p.open('x') as f:
        json.dump(obj, f)
        f.write('\n')
        f.flush()
        os.fsync(f.fileno())


def judge(*args):
    return json.loads(subprocess.check_output(['/.pumpkin/bin/sandboxctl', *map(str, args)], timeout=120))


def tick(root, call=judge):
    if root.resolve() == Path('/workspace'):
        return {'hold': 'Owner switched to fixed-reference data experiments; architecture launch retired.'}
    receipt = root/'sr50-16-launch-receipt.json'
    intent = root/'sr50-16-launch-intent.json'
    with (root/'sr50-gain-slot.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if receipt.exists():
            return call('status', read(receipt)['job'])
        if intent.exists():
            raise RuntimeError('Prior intent without receipt: manually reconcile; do not retry train.')
        assert read(root/'sr50-18-launch-intent.json')['sha256'] == PREV
        assert read(root/'sr50-18-launch-receipt.json')['job'] == 2
        prev = call('status', 2)
        if prev.get('kind') != 'status' or prev.get('job') != 2:
            raise ValueError('Wrong predecessor status')
        if prev.get('state') not in ('completed', 'failed', 'cancelled', 'canceled', 'killed'):
            return prev
        terminal = root/'sr50-job2-terminal.json'
        if not terminal.exists():
            create(terminal, prev)
        if prev['state'] != 'completed' or not (prev.get('returned') or {}).get('ok'):
            return {'hold': 'inspect unsuccessful job 2 before authorizing a new run'}
        passed = root/'sr50-16-smoke-approved.json'
        if not passed.exists() or read(passed).get('passed_archive') != SHA:
            return {'hold': 'waiting for reviewed two-rank train/score smoke'}
        archive = root/'sr50-16-dsir-fourier.tar.gz'
        if hashlib.sha256(archive.read_bytes()).hexdigest() != SHA:
            raise ValueError('Archive digest mismatch')
        create(intent, {'predecessor': 2, 'sha256': SHA})
        result = call('call', 'train', archive)
        if result.get('kind') != 'call' or type(result.get('job')) is not int or result['job'] <= 2:
            raise RuntimeError(f'Unexpected train response: {result!r}')
        create(receipt, result)
        return result


if __name__ == '__main__':
    result = tick(Path('/workspace'))
    print(json.dumps({k: v for k, v in result.items() if k != 'returned'}))
