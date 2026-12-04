"""Run the required full owner preflight on one reviewed archive, from outside its extraction dir."""
import ast
import hashlib
import io
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

TOOL=Path('/opt/start/tools/preflight.py')
API=Path('/opt/start/tools/nanotb_api.json')
# Use the reviewed owner mount; materialize a temp dump=None forwarder only for the exact container-baked score.py SHA.
ROOT=Path('/task')
PIN='86db3474fc78e58f2c9d2ce8415816225854cde37063412807fab495f351030e'
API_PIN='93902bf891f8e4084017e4ad93c41329d63e5740c5199342450fc768cd5e9fd7'
SCORE_PIN='818a91e8cc39be1da9935b0c72911442623cc14e46e7c56ead5b69ca885c0409'
SCORE_SIG_OLD='max_window=None, stateless=False, tta=False):'
SCORE_SIG_NEW='max_window=None, stateless=False, tta=False, dump=None):'
CONTROL='696c7d609f1d8292a704d2a80a4a42bbc610d6f3d4940016bac22b8d35bf1498'
CONTROL_T795='242650d2e4e1ac1f5b47c6a39fdff9bc589db52d25fe13fd9fa23f1804577549'
SMOKE='c2b9c0c13968828d9e8f44d9787151aa3aa6d860874bdfdb7319a43da26650ce'
BYTEJOIN='06ef7da39856eab3229b9c35bed160d2aabd9509f519913d507410628ec49bdb'
REC_EPISODES='520b2437eab8f4fbe1a0e7f51ec6669c3740ed81dbfafae27dd8819b3fb3ad3f'
ARGWARM_OVLP_15M='47406262c9e410013082a428d467d1c4f6db211b68a6dee56240934b44bb2940'
ARGWARM_OVLP_60M='e5b418b0b635d08f8c9ffe2c905204c2d2a28822d32489f232b26cf917fd84d9'

# CPU model shapes only; leave corpus selection, retention timing and tokenizer fitting native.
TRAIN_ARGS='--batch 2 --seq_len 1024 --short_window 256 --sliding_window 256 --rel_extent 256 --layers 4 --hidden 128 --mlp_dim 256 --heads 4 --kv_heads 2 --head_dim 32 --d_rel 8'


def score_run_accepts_dump(root=None):
    p=(ROOT if root is None else Path(root))/'nanotb/score.py'
    tree=ast.parse(p.read_bytes(),filename=str(p))
    for node in tree.body:
        if isinstance(node,ast.FunctionDef) and node.name=='run':
            names={a.arg for a in node.args.args+node.args.kwonlyargs}
            return ('dump' in names) or (node.args.kwarg is not None)
    return False


def can_prepare_compat_root(root=None):
    p=(ROOT if root is None else Path(root))/'nanotb/score.py'
    b=p.read_bytes()
    return hashlib.sha256(b).hexdigest()==SCORE_PIN and b.decode('utf-8',errors='strict').count(SCORE_SIG_OLD)==1


def prepare_nanotb_root(nanotb_root,tmp):
    if score_run_accepts_dump(nanotb_root):
        return nanotb_root
    if not can_prepare_compat_root(nanotb_root):
        raise SystemExit('HOLD: mounted score.run lacks dump keyword')
    compat=Path(tmp)/'nanotb_compat'
    shutil.copytree(nanotb_root/'nanotb',compat/'nanotb',ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    sp=compat/'nanotb/score.py'
    src=sp.read_text(encoding='utf-8')
    if src.count(SCORE_SIG_OLD)!=1:
        raise SystemExit('HOLD: unexpected score.run signature')
    sp.write_text(src.replace(SCORE_SIG_OLD,SCORE_SIG_NEW,1),encoding='utf-8')
    if not score_run_accepts_dump(compat):
        raise SystemExit('HOLD: compat score.run lacks dump keyword')
    return compat


def verify_pins(blob,root=None):
    digest=hashlib.sha256(blob).hexdigest()
    if (
        digest not in (CONTROL,CONTROL_T795,BYTEJOIN,SMOKE,REC_EPISODES,ARGWARM_OVLP_15M,ARGWARM_OVLP_60M)
        or hashlib.sha256(TOOL.read_bytes()).hexdigest()!=PIN
        or hashlib.sha256(API.read_bytes()).hexdigest()!=API_PIN
    ):
        raise SystemExit('HOLD: unreviewed preflight or archive')
    if not score_run_accepts_dump(root) and not can_prepare_compat_root(root):
        raise SystemExit('HOLD: mounted score.run lacks dump keyword')
    return digest


def run(blob,verify_only=False,root=None):
    nanotb_root=ROOT if root is None else Path(root)
    verify_pins(blob,nanotb_root)
    if verify_only:
        return
    with tempfile.TemporaryDirectory(dir='/tmp') as tmp:
        eff_root=prepare_nanotb_root(nanotb_root,tmp)
        dest=Path(tmp)/'payload';dest.mkdir()
        with tarfile.open(fileobj=io.BytesIO(blob),mode='r:gz') as tf:
            for member in tf:
                name=member.name.removeprefix('./')
                if not member.isfile() or '/' in name or not (name.endswith('.py') or name=='budget.json') or not 0<member.size<2**20:
                    raise SystemExit('HOLD: unexpected preflight member')
                with (dest/name).open('xb') as f:f.write(tf.extractfile(member).read())
        env=dict(os.environ,TMPDIR='/tmp');env.pop('NANOTB_ROOT',None)
        p=subprocess.run([sys.executable,'-IB',str(TOOL),str(dest),'--nanotb-root',str(eff_root),'--timeout','1800','--train-args',TRAIN_ARGS],cwd=tmp,env=env,capture_output=True,text=True)
        sys.stdout.write(p.stdout);sys.stderr.write(p.stderr)
        if p.returncode or 'RESULT PASS: 10 pass, 0 fail , 0 skip' not in p.stdout:
            raise SystemExit('HOLD: owner preflight did not pass all 10 checks (exit %d)'%p.returncode)


if __name__=='__main__':
    args=sys.argv[1:]
    verify_only=False
    if args and args[0]=='--verify-pins':
        verify_only=True
        args=args[1:]
    if len(args)!=1:
        raise SystemExit('usage: preflight_archive.py [--verify-pins] ARCHIVE')
    run(Path(args[0]).read_bytes(),verify_only=verify_only)
