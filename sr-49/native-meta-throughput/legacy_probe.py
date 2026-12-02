"""Measure the unchanged parent worker, not a relaxed-time reconstruction."""
import ast
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time

root = Path('/data/train')
path = root / 'sessions.jsonl.gz'
if not (path.resolve() == path and path.is_file()):
    raise SystemExit('missing native sessions')
parent = Path(__file__).resolve().parents[1] / 'ink18-system-macro-60m/recipe/train.py'
worker, = [ast.literal_eval(n.value) for n in ast.parse(parent.read_text()).body
           if isinstance(n, ast.Assign) and any(isinstance(a, ast.Name) and a.id == '_META_WORKER_CODE' for a in n.targets)]
with tempfile.TemporaryDirectory() as d:
    dest = Path(d)/'legacy.tsv'
    t = time.monotonic()
    try:
        rc = subprocess.run([sys.executable, '-I', '-c', worker, str(path), str(dest), '90'],
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=93).returncode
    except subprocess.TimeoutExpired:
        rc = 'killed'
    wall = time.monotonic()-t
    print(json.dumps(dict(worker_rc=rc, elapsed_s=round(wall,3), tsv_bytes=dest.stat().st_size if dest.is_file() else 0)))
