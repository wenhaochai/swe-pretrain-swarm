"""Check/poll v2 dispatch; only --launch with an exact reviewed branch commit and archive SHA can submit."""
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
BRANCH='sr-50/data-v2-control15-t795'; REPO=W/'data-v2-control15-t795'
ANN='75234619ad9c12c52fad05ed6b69a2bf1a3944a37221ed63e4bbb8c3ee6effb3'
TRACK='b99558bf9f2d25c3752024f276acbd92ef1485b36d2940b76f84377253c2859a'
ANN_FILE=Path('/task_live/ANNOUNCEMENTS.md'); INDEX=Path('/shared/nanotb/index.jsonl')
WRAPPER=Path(__file__).resolve().with_name('preflight_archive.py')
INTENT=W/'sr50-v2-control15-launch-intent.json'; RECEIPT=W/'sr50-v2-control15-launch-receipt.json'
ARCHIVE_SHA='242650d2e4e1ac1f5b47c6a39fdff9bc589db52d25fe13fd9fa23f1804577549'
COMMIT='0cba9762bbf6879e4855f13399a156586ac352e0'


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
                old=b'"--target_train_wall", type=float, default=3490.0'; new=old.replace(b'3490.0',b'795.0'); orig=expected[name]
                need(orig.count(old)==1 and data==orig.replace(old,new),'unexpected trainer diff')
            else:need(data==expected[name],'v2 runtime mismatch: '+name)


def run_preflight(path, verify_pins=False):
    cmd=[sys.executable,'-IB',str(WRAPPER)]
    if verify_pins:cmd.append('--verify-pins')
    need(subprocess.run([*cmd,str(path)],cwd='/tmp').returncode==0,'preflight wrapper failed')


# Pin after reviewing the real smoke log (load and scorer checks); no assumed log schema.
SMOKE_SHA='c2b9c0c13968828d9e8f44d9787151aa3aa6d860874bdfdb7319a43da26650ce'
SMOKE_RESULT_SHA='efc7f5e96df4c564a788bcf07ac67de60723386a48fdce752ebdab6b4d12dc5b'
SMOKE_JOB=4


def require_smoke():
    receipt=W/'sr50-v2-control15-smoke-launch-receipt.json'
    need(receipt.is_file(),'missing control smoke receipt')
    r=json.loads(receipt.read_bytes())
    need(r.get('kind')=='call' and r.get('job')==SMOKE_JOB,'unexpected smoke receipt')
    p=subprocess.run([CTL,'status',str(SMOKE_JOB)],capture_output=True,timeout=120)
    need(p.returncode==0,'smoke status unavailable')
    s=json.loads(p.stdout); result=s.get('returned') or {}
    need(s.get('kind')=='status' and s.get('job')==SMOKE_JOB and s.get('state')=='completed','smoke not completed')
    need(result.get('ok') is True and not result.get('error') and result.get('dev_bpb_tool_args') is None,'smoke did not pass unscored')
    need(result.get('submission_sha256')==SMOKE_SHA,'smoke archive mismatch')
    need(sha(json.dumps(result,sort_keys=True,separators=(',',':')).encode())==SMOKE_RESULT_SHA,'review smoke log and pin result')
    return receipt


def validate(args):
    need((W/'.agent_id').read_text().strip()=='sr-50','wrong agent')
    if RECEIPT.exists():print('Existing receipt; no call:',RECEIPT.read_text());return None
    need(not INTENT.exists(),'unresolved intent, reconcile before proceeding')
    need(sha((REF/'DATA_TRACK.md').read_bytes())==TRACK and sha(ANN_FILE.read_bytes())==ANN,'review owner/reference change')
    prior=json.loads((W/'sr50-inkref15-preflight-launch-receipt.json').read_bytes());need(prior.get('job')==3 and prior.get('kind')=='call','unexpected prior receipt')
    p=subprocess.run([CTL,'status','3'],capture_output=True,timeout=120);need(p.returncode in (0,2),'judge poll failed')
    s=json.loads(p.stdout)
    need(s.get('job')==3 and s.get('kind')=='status','unexpected direct status')
    need(s.get('state') in ('completed','errored','cancelled','canceled'),f"job 3 is {s.get('state')}"); terminal=W/'sr50-job3-terminal.json'
    if not terminal.exists():save(terminal,p.stdout)
    need(json.loads(terminal.read_bytes())==s,'review terminal evidence mismatch')
    need(args.archive and args.commit and args.sha,'supply exact reviewed control archive, commit, SHA')
    need(args.sha==ARCHIVE_SHA and args.commit==COMMIT,'unreviewed archive or commit')
    path=Path(args.archive).resolve();rel=path.relative_to(REPO);blob=path.read_bytes();need(len(blob)<=64*1024**2 and sha(blob)==args.sha,'archive digest/size')
    remote=subprocess.check_output(['git','-C',str(REPO),'ls-remote','origin','refs/heads/'+BRANCH],text=True).split();need(len(remote)==2 and remote[0]==args.commit,'not current published control')
    need(subprocess.check_output(['git','-C',str(REPO),'show',args.commit+':'+str(rel)])==blob,'published archive mismatch');inspect(blob)
    for fn in W.glob('sr50-*-launch-intent.json'):
        need(Path(str(fn).replace('-intent.json','-receipt.json')).exists(),'orphan intent: '+fn.name)
    smoke_receipt=require_smoke()
    for fn in W.glob('sr50-*-launch-receipt.json'):
        if fn==smoke_receipt:continue
        j=json.loads(fn.read_bytes()).get('job');need(type(j) is int and j<=3,'unexpected successor receipt')
    own=[r.get('source') or {} for line in INDEX.read_bytes().splitlines() if (r:=json.loads(line)).get('agent')=='sr-50']
    old=json.loads((W/'sr50-job1-terminal.json').read_bytes())['returned']['submission_sha256']
    runs={s.get('run') for s in own if s.get('job')==1 and s.get('digest')=='sha256:'+old}
    need(len(runs)==1 and None not in runs,'cannot identify sandbox run')
    need(not any(s.get('digest')=='sha256:'+args.sha or (s.get('run') in runs and s.get('job',-1)>3 and (s.get('job'),s.get('digest'))!=(SMOKE_JOB,'sha256:'+SMOKE_SHA)) for s in own),'already indexed control or successor')
    run_preflight(path,verify_pins=True)
    return path


def main(args):
    with (W/'sr50-gain-slot.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        path=validate(args)
        if path is None:return
        if not args.launch:print('Verified v2 control; no call in check mode.');return
        run_preflight(path)
        # The owner check can take minutes; do not rely on the earlier slot or archive snapshot.
        post_path=validate(args)
        if post_path is None:return
        need(post_path==path,'archive path changed')
        save(INTENT,json.dumps(dict(archive=args.sha,commit=args.commit,predecessor=SMOKE_JOB)).encode()+b'\n')
        out=subprocess.check_output([CTL,'call','train',str(post_path)],timeout=120); r=json.loads(out);need(r.get('kind')=='call' and type(r.get('job')) is int and r['job']>SMOKE_JOB,'ambiguous call; do not retry');save(RECEIPT,out);print(out.decode())


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--archive');p.add_argument('--commit');p.add_argument('--sha');p.add_argument('--launch',action='store_true');main(p.parse_args())
