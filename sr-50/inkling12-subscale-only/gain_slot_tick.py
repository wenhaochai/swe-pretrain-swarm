"""Check the slot once. Persist intent before the external call to survive interruption."""
import fcntl
import hashlib
import json
from pathlib import Path
import subprocess

ROOT = Path('/workspace')
CTL = '/.pumpkin/bin/sandboxctl'
SHA = '275d6ef0a29bba628771c6afb8579a6884db07a214e67d1e39d9a3b5ce8b0af7'


def judge(*args):
    r = subprocess.run([CTL, *map(str, args)], capture_output=True, text=True, timeout=120)
    if not r.stdout.strip():
        raise RuntimeError(r.stderr or f'judge exit {r.returncode}')
    return json.loads(r.stdout)


def record(path, value):
    with path.open('x') as f:
        json.dump(value, f)
        f.write('\n')


def tick(root=ROOT, call=judge, digest=SHA):
    with (root/'sr50-gain-slot.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        receipt = root/'sr50-12-launch-receipt.json'
        intent = root/'sr50-12-launch-intent.json'
        if receipt.exists():
            job = json.loads(receipt.read_text())['job']
            return call('status', job)
        if intent.exists():
            raise RuntimeError('Existing launch intent without receipt: reconcile manually, do not resubmit.')
        status = call('status', 0)
        if status.get('kind') != 'status' or status.get('job') != 0:
            raise ValueError(status)
        if status.get('state') not in ('done', 'completed', 'finished', 'failed', 'cancelled', 'canceled', 'killed'):
            return status  # Unknown states require inspection; never launch on them.
        terminal = root/'sr50-job0-terminal.json'
        if not terminal.exists():
            record(terminal, status)
        archive = root/'sr50-12gain.tar.gz'
        if hashlib.sha256(archive.read_bytes()).hexdigest() != digest:
            raise ValueError('Trial archive digest mismatch')
        record(intent, dict(predecessor=0, sha256=digest))
        reply = call('call', 'train', archive)
        if reply.get('kind') != 'call' or type(reply.get('job')) is not int:
            raise RuntimeError(reply)
        record(receipt, reply)
        return reply


if __name__ == '__main__':
    print(json.dumps(tick()))
