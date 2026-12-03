"""Run the production-shaped (D=1024), short-row view gate on the CPU interpreter."""
from contextlib import ExitStack
import os
from pathlib import Path
import sys

os.environ['TRITON_INTERPRET'] = '1'
os.environ['CUDA_VISIBLE_DEVICES'] = ''
root = Path(__file__).resolve().parent
sys.path.insert(0, str(root/'job'))
import torch
import view_preflight as pf
sys.path.append(str(root.parent/'d-prod-ar-replay'))
from check_parity import enable_interpreter_rne

assert pf.model._HAS_TRITON
with ExitStack() as stack:
    enable_interpreter_rne(stack)
    pf.check(torch.device('cpu'), 1024, 5657)
