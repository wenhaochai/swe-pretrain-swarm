"""One-shot local args8 dispatch after a verified official one-hour control. Outside the recipe."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from hour_readout import DIGESTS, inspect

CTL = '/.pumpkin/bin/sandboxctl'
RULES = {'README.md': '7dcae478c896d44762f665bf2286b70c0ff175d4e63b11ef51ce0d1cdac4d29e',
         'ANNOUNCEMENTS.md': '567ccd9f4bedef3eaa0826fc34c51819839f79f7aae9ff634c009391f0a56adf'}


def next_action(status, rows, job):
    if status.get('kind') != 'status' or status.get('job') != job: return 'inspect'
    if status.get('state') in ('queued', 'running'): return 'wait'
    if status.get('state') != 'completed': return 'inspect'
    r = status.get('returned') or {}
    if not (r.get('ok') is True and r.get('submission_sha256') == DIGESTS['control']): return 'inspect'
    # A sandbox job number is reused across launches. Bind to the digest
    # already verified against status; reject duplicates even if scores agree.
    exact = [row for row in rows if row.get('source', {}).get('digest') == 'sha256:' + DIGESTS['control']]
    record = inspect(exact, 'control', job)
    if record['state'] == 'pending_index': return 'wait_index'
    if record['state'] != 'valid' or record['dev_bpb_tool_args'] != r.get('dev_bpb_tool_args'): return 'inspect'
    return 'stop_target' if record['dev_bpb_tool_args'] <= .1 else 'launch'


def run(state, prior_receipt):
    source = json.loads(prior_receipt.read_text())
    assert source['returncode'] == 0 and source['digest'] == DIGESTS['control']
    predecessor = json.loads(source['stdout']); job = predecessor['job']
    assert predecessor['kind'] == 'call' and type(job) is int
    archive = HERE/'sr51-onepass-args8-60m.tar.gz'
    with (state/'lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        receipt = state/'dispatch.json'
        if receipt.exists(): raise RuntimeError('dispatch already attempted')
        deadline = time.monotonic() + 24*3600; last = None
        while time.monotonic() < deadline:
            status = json.loads(subprocess.check_output([CTL,'status',str(job)],timeout=60))
            rows = []
            if status.get('state') == 'completed':
                with Path('/shared/nanotb/index.jsonl').open() as f: rows = [json.loads(s) for s in f if s.strip()]
            action = next_action(status,rows,job)
            if (status.get('state'),action) != last:
                last = (status.get('state'),action); print(time.strftime('%FT%TZ',time.gmtime()),job,*last,flush=True)
            if action in ('wait','wait_index'): time.sleep(180); continue
            if action != 'launch': return
            for name,h in RULES.items():
                if hashlib.sha256((Path('/task_live')/name).read_bytes()).hexdigest()!=h:
                    raise RuntimeError('live rules changed')
            digest = hashlib.sha256(archive.read_bytes()).hexdigest()
            if digest != DIGESTS['args8']: raise RuntimeError('archive changed')
            with receipt.open('x') as f:
                json.dump(dict(digest=digest,control_job=job,phase='dispatching'),f); f.flush(); os.fsync(f.fileno())
            p = subprocess.run([CTL,'call','train',str(archive)],capture_output=True,text=True,timeout=180)
            tmp = state/'returned.tmp'; tmp.write_text(json.dumps(dict(digest=digest,control_job=job,
                returncode=p.returncode,stdout=p.stdout,stderr=p.stderr),indent=2)); tmp.replace(receipt)
            print(p.stdout,p.stderr,flush=True); return
        print('expired without dispatch',flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__); ap.add_argument('state',type=Path); ap.add_argument('control_receipt',type=Path)
    a = ap.parse_args(); run(a.state,a.control_receipt)
