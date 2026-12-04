"""Run the required full owner preflight on one reviewed archive, from outside its extraction dir."""
import ast
import hashlib
import io
import os
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

TOOL=Path('/opt/start/tools/preflight.py')
API=Path('/opt/start/tools/nanotb_api.json')
# Use the reviewed owner mount for both the source check and the dynamic checker.
ROOT=Path('/task')
PIN='86db3474fc78e58f2c9d2ce8415816225854cde37063412807fab495f351030e'
API_PIN='93902bf891f8e4084017e4ad93c41329d63e5740c5199342450fc768cd5e9fd7'
CONTROL='696c7d609f1d8292a704d2a80a4a42bbc610d6f3d4940016bac22b8d35bf1498'
SMOKE='c2b9c0c13968828d9e8f44d9787151aa3aa6d860874bdfdb7319a43da26650ce'
BYTEJOIN='06ef7da39856eab3229b9c35bed160d2aabd9509f519913d507410628ec49bdb'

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


def verify_pins(blob,root=None):
    digest=hashlib.sha256(blob).hexdigest()
    if (
        digest not in (CONTROL,BYTEJOIN,SMOKE)
        or hashlib.sha256(TOOL.read_bytes()).hexdigest()!=PIN
        or hashlib.sha256(API.read_bytes()).hexdigest()!=API_PIN
    ):
        raise SystemExit('HOLD: unreviewed preflight or archive')
    if not score_run_accepts_dump(root):
        raise SystemExit('HOLD: mounted score.run lacks dump keyword')
    return digest


def run(blob,verify_only=False,root=None):
    nanotb_root=ROOT if root is None else Path(root)
    verify_pins(blob,nanotb_root)
    if verify_only:
        return
    with tempfile.TemporaryDirectory(dir='/tmp') as tmp:
        dest=Path(tmp)/'payload';dest.mkdir()
        with tarfile.open(fileobj=io.BytesIO(blob),mode='r:gz') as tf:
            for member in tf:
                name=member.name.removeprefix('./')
                if not member.isfile() or '/' in name or not (name.endswith('.py') or name=='budget.json') or not 0<member.size<2**20:
                    raise SystemExit('HOLD: unexpected preflight member')
                with (dest/name).open('xb') as f:f.write(tf.extractfile(member).read())
        env=dict(os.environ,TMPDIR='/tmp');env.pop('NANOTB_ROOT',None)
        p=subprocess.run([sys.executable,'-IB',str(TOOL),str(dest),'--nanotb-root',str(nanotb_root),'--timeout','1800','--train-args',TRAIN_ARGS],cwd=tmp,env=env,capture_output=True,text=True)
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
