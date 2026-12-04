"""Check/poll v2 control smoke dispatch; only --launch with exact reviewed smoke commit and archive SHA can submit."""
import argparse
import fcntl
import hashlib
import io
import json
import os
import subprocess
import sys
import tarfile
from pathlib import Path

W=Path('/workspace'); REF=Path('/opt/start/data_ref'); CTL='/.pumpkin/bin/sandboxctl'
BRANCH='sr-50/data-v2-control15-smoke'; REPO=W/'data-v2-control15-smoke'
ANN='75234619ad9c12c52fad05ed6b69a2bf1a3944a37221ed63e4bbb8c3ee6effb3'
TRACK='b99558bf9f2d25c3752024f276acbd92ef1485b36d2940b76f84377253c2859a'
ANN_FILE=Path('/task_live/ANNOUNCEMENTS.md'); INDEX=Path('/shared/nanotb/index.jsonl')
WRAPPER=Path(__file__).resolve().with_name('preflight_archive.py')
INTENT=W/'sr50-v2-control15-smoke-launch-intent.json'; RECEIPT=W/'sr50-v2-control15-smoke-launch-receipt.json'
ARCHIVE_SHA='c2b9c0c13968828d9e8f44d9787151aa3aa6d860874bdfdb7319a43da26650ce'
COMMIT='175b556f2e85aefc4e2c3d6538a7ba27849bddc1'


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
                b=json.loads(data); need(b=={'seconds':900,'test_time_adaptation':False,'smoke':True} and b['test_time_adaptation'] is False and b['smoke'] is True,'expected v2 smoke budget')
            elif name=='train.py':
                old=b'"--target_train_wall", type=float, default=3490.0'; new=old.replace(b'3490.0',b'835.0'); orig=expected[name]
                need(orig.count(old)==1 and data==orig.replace(old,new),'unexpected trainer diff')
            else:need(data==expected[name],'v2 runtime mismatch: '+name)


def run_preflight(path, verify_pins=False):
    cmd=[sys.executable,'-IB',str(WRAPPER)]
    if verify_pins:cmd.append('--verify-pins')
    need(subprocess.run([*cmd,str(path)],cwd='/tmp').returncode==0,'preflight wrapper failed')


def validate(args):
    need((W/'.agent_id').read_text().strip()=='sr-50','wrong agent')
    if RECEIPT.exists():print('Existing smoke receipt; no call:',RECEIPT.read_text());return None
    need(not INTENT.exists(),'unresolved smoke intent, reconcile before proceeding')
    need(sha((REF/'DATA_TRACK.md').read_bytes())==TRACK and sha(ANN_FILE.read_bytes())==ANN,'review owner/reference change')
    prior=json.loads((W/'sr50-inkref15-preflight-launch-receipt.json').read_bytes());need(prior.get('job')==3 and prior.get('kind')=='call','unexpected prior receipt')
    p=subprocess.run([CTL,'status','3'],capture_output=True,timeout=120);need(p.returncode in (0,2),'judge poll failed')
    s=json.loads(p.stdout)
    need(s.get('job')==3 and s.get('kind')=='status','unexpected direct status')
    need(s.get('state') in ('completed','errored','cancelled','canceled'),f"job 3 is {s.get('state')}"); terminal=W/'sr50-job3-terminal.json'
    if not terminal.exists():save(terminal,p.stdout)
    need(json.loads(terminal.read_bytes())==s,'review terminal evidence mismatch')
    need(args.archive and args.commit and args.sha,'supply exact reviewed smoke archive, commit, SHA')
    need(args.sha==ARCHIVE_SHA and args.commit==COMMIT,'unreviewed smoke archive or commit')
    path=Path(args.archive).resolve();rel=path.relative_to(REPO);blob=path.read_bytes();need(len(blob)<=64*1024**2 and sha(blob)==args.sha,'archive digest/size')
    remote=subprocess.check_output(['git','-C',str(REPO),'ls-remote','origin','refs/heads/'+BRANCH],text=True).split();need(len(remote)==2 and remote[0]==args.commit,'not current published smoke')
    need(subprocess.check_output(['git','-C',str(REPO),'show',args.commit+':'+str(rel)])==blob,'published smoke archive mismatch');inspect(blob)
    for fn in W.glob('sr50-*-launch-intent.json'):
        need(Path(str(fn).replace('-intent.json','-receipt.json')).exists(),'orphan intent: '+fn.name)
    for fn in W.glob('sr50-*-launch-receipt.json'):
        j=json.loads(fn.read_bytes()).get('job');need(type(j) is int and j<=3,'unexpected successor receipt')
    own=[r.get('source') or {} for line in INDEX.read_bytes().splitlines() if (r:=json.loads(line)).get('agent')=='sr-50']
    old=json.loads((W/'sr50-job1-terminal.json').read_bytes())['returned']['submission_sha256']
    runs={s.get('run') for s in own if s.get('job')==1 and s.get('digest')=='sha256:'+old}
    need(len(runs)==1 and None not in runs,'cannot identify sandbox run')
    need(not any(s.get('digest')=='sha256:'+args.sha or (s.get('run') in runs and s.get('job',-1)>3) for s in own),'already indexed smoke or successor')
    run_preflight(path,verify_pins=True)
    return path


def main(args):
    with (W/'sr50-gain-slot.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        path=validate(args)
        if path is None:return
        if not args.launch:print('Verified v2 control smoke; no call in check mode.');return
        run_preflight(path)
        post_path=validate(args)
        if post_path is None:return
        need(post_path==path,'archive path changed')
        save(INTENT,json.dumps(dict(archive=args.sha,commit=args.commit,predecessor=3,smoke=True)).encode()+b'\n')
        out=subprocess.check_output([CTL,'call','train',str(post_path)],timeout=120); r=json.loads(out);need(r.get('kind')=='call' and type(r.get('job')) is int and r['job']==4,'ambiguous smoke call; do not retry');save(RECEIPT,out);print(out.decode())


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--archive');p.add_argument('--commit');p.add_argument('--sha');p.add_argument('--launch',action='store_true');main(p.parse_args())
