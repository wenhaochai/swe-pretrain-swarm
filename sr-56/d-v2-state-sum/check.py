"""Recheck the mounted base and exercise the actual v2 backward with interpreter RNE."""
from contextlib import ExitStack
import hashlib
import json
import os
from pathlib import Path
import sys

here=Path(__file__).resolve().parent
base=Path('/opt/start/data_ref');paths=sorted([*base.glob('*.py'),base/'budget.json'])
assert (here/'base.sha256').read_text()==''.join(hashlib.sha256(p.read_bytes()).hexdigest()+'  '+p.name+'\n' for p in paths)
assert {p.name for p in paths if p.read_bytes()!=(here/'job'/p.name).read_bytes()}=={'train.py','inkling_attnres_v2.py'}
os.environ['TRITON_INTERPRET']='1';sys.path[:0]=[str(here/'job'),str(Path(sys.argv[1]).resolve())]
import torch
from check_parity import enable_interpreter_rne
from state_gate import check
with ExitStack() as stack:
    torch.set_num_threads(1);enable_interpreter_rne(stack);print(json.dumps(check(torch.device('cpu'),1024)))
