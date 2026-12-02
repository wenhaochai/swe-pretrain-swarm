"""One-shot local dispatch of the tested control after job 3; never included in the recipe."""
import argparse
import fcntl
import hashlib
import json
from pathlib import Path
import subprocess
import time

HERE = Path(__file__).resolve().parent
CTL = '/.pumpkin/bin/sandboxctl'
DIGEST = '59dfd4bb2f7d323bb773e3239cc39b5f3c3f9ed68f278c48c64b160b220797c6'
RULES = {'README.md': '7dcae478c896d44762f665bf2286b70c0ff175d4e63b11ef51ce0d1cdac4d29e',
         'ANNOUNCEMENTS.md': '0fc5f4b0d688e6af5febfe45b9e145688ad86615a01d38fb20cbd3e50e7dd542'}


def decision(reply):
    if reply.get('kind') != 'status' or reply.get('job') != 3:
        return 'inspect'
    if reply.get('state') in ('queued', 'running'):
        return 'wait'
    if reply.get('state') != 'completed':
        return 'inspect'
    r = reply.get('returned') or {}
    if (r.get('ok') is not True or r.get('killed') or r.get('over_budget')
            or r.get('submission_sha256') != 'ad64c3a89e6234fd6713aeeac863b4186b0f26003521ae95511482890795ece6'
            or any(r.get(k) is not True for k in ('causal_check', 'roundtrip_check'))
            or any(k in r and r[k] is not True for k in ('offsets_check', 'stateless_check'))):
        # Compact status omits some checks; full index validation is separate from slot release.
        return 'inspect'
    y = r.get('dev_bpb_tool_args')
    if not isinstance(y, (float, int)) or not 0 < y < float('inf'):
        return 'inspect'
    return 'stop-target' if y <= .100 else 'launch'


def run(directory):
    directory.mkdir(exist_ok=True)
    with (directory / 'lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        receipt = directory / 'dispatch.json'
        if receipt.exists():
            raise SystemExit('Dispatch already attempted. Inspect receipt; not retrying.')
        archive = HERE / 'sr51-inkling2-unloop24-xsa-mhar-60m.tar.gz'
        deadline = time.monotonic() + 24 * 3600
        last = None
        while time.monotonic() < deadline:
            p = subprocess.run([CTL, 'status', '3'], capture_output=True, text=True, timeout=60)
            reply = json.loads(p.stdout)
            action = decision(reply) if p.returncode == 0 else 'inspect'
            now = (reply.get('state'), action)
            if now != last:
                print(time.strftime('%FT%TZ', time.gmtime()), *now, flush=True)
                last = now
            if action == 'wait':
                time.sleep(180)
                continue
            if action != 'launch':
                return
            if hashlib.sha256(archive.read_bytes()).hexdigest() != DIGEST:
                raise SystemExit('Staged archive changed. Inspect before submitting.')
            for filename, digest in RULES.items():
                if hashlib.sha256((Path('/task_live') / filename).read_bytes()).hexdigest() != digest:
                    raise SystemExit('Campaign instructions changed. Inspect before submitting.')
            # Reserve durably before the RPC; an ambiguous return cannot cause a second call.
            with receipt.open('x') as f:
                json.dump({'digest': DIGEST, 'phase': 'dispatching'}, f)
            p = subprocess.run([CTL, 'call', 'train', str(archive)], capture_output=True, text=True, timeout=180)
            record = dict(digest=DIGEST, returncode=p.returncode, stdout=p.stdout, stderr=p.stderr)
            tmp = directory / 'receipt.tmp'
            tmp.write_text(json.dumps(record, indent=2) + '\n'); tmp.replace(receipt)
            print(p.stdout, p.stderr, flush=True)
            return
        print('24-hour handoff expired; no submission.', flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('state_dir', type=Path)
    run(ap.parse_args().state_dir)
