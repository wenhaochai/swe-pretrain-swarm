"""Single-use diagnostic launcher. Refuse an ambiguous previous call; never submit the control."""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess

root = Path('/workspace')
here = Path(__file__).resolve().parent
repo = here.parents[2]
archive = repo/'sr-50/data-inkref15-preflight/preflight.tar.gz'
sha = '5b4cbe05e446217ab3d26538588656d0fba1826b7b9c8308953a64a83dbbd855'
ref = Path('/opt/start/data_ref')
manifest = json.loads((repo/'tests/sr-50/data-inkref15-control/checked.json').read_text())
intent = root/'sr50-inkref15-preflight-launch-intent.json'
receipt = root/'sr50-inkref15-preflight-launch-receipt.json'

def save(p, obj):
    with p.open('x') as f:
        json.dump(obj, f); f.write('\n'); f.flush(); os.fsync(f.fileno())

def digest(p): return hashlib.sha256(p.read_bytes()).hexdigest()

with (root/'sr50-gain-slot.lock').open('a') as lock:
    fcntl.flock(lock, fcntl.LOCK_EX)
    if receipt.exists():
        print(receipt.read_text()); raise SystemExit
    if intent.exists(): raise RuntimeError('Prior intent; reconcile manually, do not retry')
    assert digest(archive) == sha and digest(ref/'DATA_TRACK.md') == manifest['track_sha256']
    assert all(digest(ref/k) == v for k,v in manifest['official_members_sha256'].items())
    checks = json.loads((here/'checked.json').read_bytes()); assert checks['sha256'] == sha and checks['reduced_cpu_checkpoint_reload'] and not checks['gpu_tested']
    assert not (root/'sr50-16-launch-intent.json').exists()
    assert json.loads((root/'sr50-job2-terminal.json').read_bytes())['state'] == 'errored'
    ctl = '/.pumpkin/bin/sandboxctl'
    status = subprocess.run([ctl,'status','2'],capture_output=True,text=True,timeout=120)
    assert status.returncode == 2 and json.loads(status.stdout)['state'] == 'errored'
    save(intent,dict(sha256=sha,kind='GPU preflight only',predecessor=2))
    result = json.loads(subprocess.check_output([ctl,'call','train',str(archive)],timeout=120)); print(result,flush=True)
    assert result.get('kind') == 'call' and type(result.get('job')) is int and result['job'] > 2
    save(receipt,result)
