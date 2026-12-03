"""Check/poll v2 dispatch; only --launch with an exact reviewed branch commit and archive SHA can submit."""
import argparse
import fcntl
import hashlib
import io
import json
import os
import subprocess
import tarfile
from pathlib import Path

W=Path('/workspace'); REF=Path('/opt/start/data_ref'); CTL='/.pumpkin/bin/sandboxctl'
BRANCH='sr-50/data-v2-control15'; REPO=W/'data-v2-control15'
ANN='3c8232966a08a953863970fbcabd7526398d559b555b7392851f0db3d7c40d3b'
TRACK='b99558bf9f2d25c3752024f276acbd92ef1485b36d2940b76f84377253c2859a'
INTENT=W/'sr50-v2-control15-launch-intent.json'; RECEIPT=W/'sr50-v2-control15-launch-receipt.json'


def need(ok, why):
    if not ok: raise SystemExit('HOLD: '+why)


def sha(b):return hashlib.sha256(b).hexdigest()


def save(path, data):
    with path.open('xb') as f: f.write(data); f.flush(); os.fsync(f.fileno())
    fd=os.open(path.parent,os.O_DIRECTORY)
    try:os.fsync(fd)
    finally:os.close(fd)


def inspect(blob):
    expected={p.name:p.read_bytes() for p in REF.glob('*.py')}; expected['budget.json']=None
    with tarfile.open(fileobj=io.BytesIO(blob),mode='r:gz') as tf:
        members=tf.getmembers(); names=[m.name.removeprefix('./') for m in members]
        need(len(names)==len(set(names)) and set(names)==set(expected),'unexpected archive members')
        for m,name in zip(members,names):
            need(m.isfile() and 0<m.size<2**20,'unexpected member type or size'); data=tf.extractfile(m).read()
            if name=='budget.json':
                b=json.loads(data); need(b=={'seconds':900,'test_time_adaptation':False} and b['test_time_adaptation'] is False,'expected v2 short budget')
            elif name=='train.py':
                old=b'"--target_train_wall", type=float, default=3490.0'; new=old.replace(b'3490.0',b'835.0'); orig=expected[name]
                need(orig.count(old)==1 and data in (orig,orig.replace(old,new)),'unexpected trainer diff')
            else:need(data==expected[name],'v2 runtime mismatch: '+name)


def main(args):
    with (W/'sr50-gain-slot.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        need((W/'.agent_id').read_text().strip()=='sr-50','wrong agent')
        if RECEIPT.exists():print('Existing receipt; no call:',RECEIPT.read_text());return
        need(not INTENT.exists(),'unresolved intent, reconcile before proceeding')
        need(sha((REF/'DATA_TRACK.md').read_bytes())==TRACK and sha(Path('/task_live/ANNOUNCEMENTS.md').read_bytes())==ANN,'review owner/reference change')
        prior=json.loads((W/'sr50-inkref15-preflight-launch-receipt.json').read_bytes());need(prior.get('job')==3 and prior.get('kind')=='call','unexpected prior receipt')
        p=subprocess.run([CTL,'status','3'],capture_output=True,timeout=120);need(p.returncode in (0,2),'judge poll failed'); s=json.loads(p.stdout);need(s.get('job')==3 and s.get('kind')=='status','unexpected direct status')
        need(s.get('state') in ('completed','errored','cancelled','canceled'),f"job 3 is {s.get('state')}"); terminal=W/'sr50-job3-terminal.json'
        if not terminal.exists():save(terminal,p.stdout)
        need(json.loads(terminal.read_bytes())==s,'review terminal evidence mismatch')
        need(args.archive and args.commit and args.sha,'supply exact reviewed control archive, commit, SHA')
        need(args.sha=='696c7d609f1d8292a704d2a80a4a42bbc610d6f3d4940016bac22b8d35bf1498' and args.commit=='5dc93b352398cde332fe0767676c3bcc97f5edfa','unreviewed archive or commit')
        path=Path(args.archive).resolve();rel=path.relative_to(REPO);blob=path.read_bytes();need(len(blob)<=64*1024**2 and sha(blob)==args.sha,'archive digest/size')
        remote=subprocess.check_output(['git','-C',str(REPO),'ls-remote','origin','refs/heads/'+BRANCH],text=True).split();need(len(remote)==2 and remote[0]==args.commit,'not current published control')
        need(subprocess.check_output(['git','-C',str(REPO),'show',args.commit+':'+str(rel)])==blob,'published archive mismatch');inspect(blob)
        for fn in W.glob('sr50-*-launch-intent.json'):
            need(Path(str(fn).replace('-intent.json','-receipt.json')).exists(),'orphan intent: '+fn.name)
        for fn in W.glob('sr50-*-launch-receipt.json'):
            j=json.loads(fn.read_bytes()).get('job');need(type(j) is int and j<=3,'unexpected successor receipt')
        own=[r.get('source') or {} for line in Path('/shared/nanotb/index.jsonl').read_bytes().splitlines() if (r:=json.loads(line)).get('agent')=='sr-50']; old=json.loads((W/'sr50-job1-terminal.json').read_bytes())['returned']['submission_sha256'];runs={s.get('run') for s in own if s.get('job')==1 and s.get('digest')=='sha256:'+old}
        need(len(runs)==1 and None not in runs,'cannot identify sandbox run');need(not any(s.get('digest')=='sha256:'+args.sha or (s.get('run') in runs and s.get('job',-1)>3) for s in own),'already indexed control or successor')
        if not args.launch:print('Verified v2 control; no call in check mode.');return
        save(INTENT,json.dumps(dict(archive=args.sha,commit=args.commit,predecessor=3)).encode()+b'\n')
        out=subprocess.check_output([CTL,'call','train',str(path)],timeout=120); r=json.loads(out);need(r.get('kind')=='call' and type(r.get('job')) is int and r['job']>3,'ambiguous call; do not retry');save(RECEIPT,out);print(out.decode())


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--archive');p.add_argument('--commit');p.add_argument('--sha');p.add_argument('--launch',action='store_true');main(p.parse_args())
