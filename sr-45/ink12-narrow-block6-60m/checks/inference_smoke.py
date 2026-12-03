"""Run against a local scratch checkpoint; pass --device cuda for the actual GPU path."""
import argparse
from pathlib import Path
import sys

import torch

sys.path.insert(0, '/task')
from nanotb.score import load_model

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('ckpt', type=Path)
p.add_argument('--device', choices=('cpu', 'cuda'), required=True)
a = p.parse_args()
device = torch.device(a.device)
model = load_model(str(Path(__file__).resolve().parents[1]), str(a.ckpt), device).eval()
# As in the scorer, load ordinary parameters before entering inference mode.
with torch.inference_mode():
    ids = torch.arange(1, 65, device=device).view(1, -1)
    changed = ids.clone()
    changed[:, 32:] = ids[:, 32:].flip(1)
    first = model.logits(ids)
    other = model.logits(changed)
    again = model.logits(ids)
    assert first.shape[:2] == (1, 64) and torch.isfinite(first).all() and torch.isfinite(other).all()
    torch.testing.assert_close(first, again, atol=0, rtol=0)
    torch.testing.assert_close(first[:, :32], other[:, :32], atol=0, rtol=0)
    print(f'{device}: inference-mode replay and causal prefix matched; shape={tuple(first.shape)}')
