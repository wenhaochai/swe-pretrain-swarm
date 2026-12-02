"""Verify local/global RoPE routing and document resets in the actual screened model."""
import ast
import shutil
import sys
import tempfile
from pathlib import Path

import torch

here = Path(__file__).resolve().parent
parent = here.parents[1] / 'sr-12/exp04-a15m-qwen3-winner'
source = (here / 'compare.py').read_text()
variants = [n for n in ast.walk(ast.parse(source)) if isinstance(n, ast.If) and
            ast.unparse(n.test) == "label == 'short'"]
body, = variants
ns = {'label': 'short', 'model': (parent / 'model.py').read_text()}
exec(compile(ast.Module(body=[body], type_ignores=[]), '<frozen variant>', 'exec'), ns)
with tempfile.TemporaryDirectory() as td:
    tmp = Path(td)
    for p in parent.glob('*.py'):
        if p.name != 'model.py':
            shutil.copy(p, tmp / p.name)
    (tmp / 'model.py').write_text(ns['model'])
    sys.path.insert(0, str(tmp))
    import model as m
    torch.set_num_threads(1)
    cfg = dict(m.CONFIG, layers=6, hidden=64, inter=160, heads=4, kv_heads=2, head_dim=16, vocab=128)
    net = m.ParallelQwen3Winner(cfg)
    net.init_weights(1)
    seen = []
    def capture(block, args):
        seen.append((block.is_sliding, args[1].clone(), args[2].clone()))
    for block in net.layers:
        block.register_forward_pre_hook(capture)
    ids = torch.tensor([11, 6, 3, 4, 8, 27, 73, 3, 24])
    with torch.no_grad():
        joined = net.hidden(ids, torch.tensor([0, 4, 9], dtype=torch.int32))
        assert len(seen) == 6
        for i, (sliding, cos, sin) in enumerate(seen):
            assert sliding == (i < 5)
            pos = torch.tensor([0, 1, 2, 3, 0, 1, 2, 3, 4], dtype=torch.float64)
            f = (128. if sliding else 500000.) ** (-torch.arange(0, 16, 2, dtype=torch.float64) / 16)
            angles = torch.outer(pos, f).repeat(1, 2)
            torch.testing.assert_close(cos, angles.cos().float(), rtol=0, atol=3e-7)
            torch.testing.assert_close(sin, angles.sin().float(), rtol=0, atol=3e-7)
        split = net.hidden(ids[4:], torch.tensor([0, 5], dtype=torch.int32))
        assert torch.equal(joined[4:], split)
print('All six layers used expected rotation tables; document reset and separate suffix agree.')
