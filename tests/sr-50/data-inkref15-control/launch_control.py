"""Check the v1 control handoff. Only --launch <exact SHA> can spend a slot."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import runpy
import subprocess

ROOT = Path('/workspace')
HERE = Path(__file__).resolve().parent
ARCHIVE = HERE.parents[2]/'sr-50/data-inkref15-control/submission.tar.gz'
SHA = 'df0856bf0032130def87f1b193d83304b8fd3e3df757b732b196382360d57149'
CTL = '/.pumpkin/bin/sandboxctl'


def require(ok, reason):
    if not ok:
        raise SystemExit('HOLD: ' + reason)


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def save(p, obj):
    with p.open('x') as f:
        json.dump(obj, f); f.write('\n'); f.flush(); os.fsync(f.fileno())
    fd = os.open(p.parent, os.O_DIRECTORY)
    try: os.fsync(fd)
    finally: os.close(fd)


def main(launch):
    intent = ROOT/'sr50-inkref15-control-launch-intent.json'
    receipt = ROOT/'sr50-inkref15-control-launch-receipt.json'
    with (ROOT/'sr50-gain-slot.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if receipt.exists():
            print('Existing control receipt (no call):', receipt.read_text()); return
        require(not intent.exists(), 'unresolved control launch intent; reconcile manually')
        require(launch in (None, SHA), 'expected exact control archive SHA')
        require((ROOT/'.agent_id').read_text().strip() == 'sr-50', 'wrong agent')
        require(digest(ARCHIVE) == SHA, 'control archive changed')
        manifest = HERE/'checked.json'
        require(digest(manifest) == '65d88db9f943096693145ce3ed1c560b372deeed31c6f4e2e2904666830d0e27', 'manifest changed')
        m = json.loads(manifest.read_bytes()); ref = Path('/opt/start/data_ref')
        require(digest(ref/'DATA_TRACK.md') == m['track_sha256'] and all(digest(ref/k) == v for k,v in m['official_members_sha256'].items()), 'reference changed; repin')
        require(digest(Path('/task_live/ANNOUNCEMENTS.md')) == '253210c19c5c9d5860d8d6a41485bc7588b3e22a05a7065c995b22c048de3006', 'owner notices changed; review them')
        prior = json.loads((ROOT/'sr50-inkref15-preflight-launch-receipt.json').read_bytes())
        require(prior.get('kind') == 'call' and prior.get('job') == 3, 'wrong diagnostic receipt')
        for p in ROOT.glob('sr50-*-launch-receipt.json'):
            j = json.loads(p.read_bytes()).get('job'); require(type(j) is int and j <= 3, 'another successor already accepted')
        rows = [json.loads(l) for l in Path('/shared/nanotb/index.jsonl').read_bytes().splitlines() if l.strip()]
        own = [r.get('source') or {} for r in rows if r.get('agent') == 'sr-50']
        job1_sha = json.loads((ROOT/'sr50-job1-terminal.json').read_bytes())['returned']['submission_sha256']
        runs = {s.get('run') for s in own if s.get('job') == 1 and s.get('digest') == 'sha256:'+job1_sha}
        require(len(runs) == 1 and None not in runs, 'ambiguous current sandbox run')
        require(not any(s.get('digest') == 'sha256:'+SHA or (s.get('run') in runs and s.get('job', -1) > 3) for s in own), 'indexed control or successor exists')
        p = subprocess.run([CTL,'status','3'], text=True, capture_output=True, timeout=120)
        require(p.returncode in (0,2), 'status request failed')
        status = json.loads(p.stdout)
        checker = ROOT/'data-inkref15-preflight/tests/sr-50/data-inkref15-preflight/evidence.py'
        require(digest(checker) == '61c506e1e952d91bf736dbc80ff65d8e85cba3a0bf32b04a0e4cce250af3a7c1', 'unrecognized evidence checker')
        report = runpy.run_path(str(checker))['inspect'](status)
        require(report['evidence'] == 'verified pass', json.dumps(report))
        terminal = ROOT/'sr50-job3-terminal.json'
        require(terminal.exists() and json.loads(terminal.read_bytes()) == status, 'preserve and review terminal evidence first')
        if launch is None:
            print('Checks passed; no launch requested.'); return
        save(intent, dict(sha256=SHA, predecessor=3, kind='unchanged v1 840s control'))
        r = json.loads(subprocess.check_output([CTL,'call','train',str(ARCHIVE)], timeout=120))
        require(r.get('kind') == 'call' and type(r.get('job')) is int and r['job'] > 3, 'ambiguous call; do not retry')
        save(receipt, r); print(json.dumps(r))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--launch', metavar='SHA256'); main(parser.parse_args().launch)
