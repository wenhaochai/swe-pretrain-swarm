"""Check the literal candidate operation against per-document slices, including gradients."""
import ast
import textwrap
from pathlib import Path
from types import SimpleNamespace

import torch

body = ast.parse(Path(__file__).with_name('compare.py').read_text())
lag, = [n.value.value for n in ast.walk(body) if isinstance(n, ast.Assign)
        and any(isinstance(t, ast.Name) and t.id == 'lag' for t in n.targets)]
ns = {'torch': torch}
exec('def shift(self, v, cu_seqlens):\n' + textwrap.indent(textwrap.dedent(lag), '    ') + '    return v\n', ns)
for bounds in ([0, 1], [0, 1, 3, 4, 9], [0, 17]):
    x = torch.arange(bounds[-1]*16, dtype=torch.float32).view(-1, 2, 8).requires_grad_()
    for local in (True, False):
        y = ns['shift'](SimpleNamespace(is_sliding=local), x, torch.tensor(bounds, dtype=torch.int32))
        chunks = []
        for l, h in zip(bounds, bounds[1:]):
            part = x[l:h]
            chunks.append(torch.cat((part[..., :4], torch.cat((part[:1], part[:-1]))[..., 4:]), -1) if local else part)
        ref = torch.cat(chunks)
        assert torch.equal(y, ref)
        w = x.detach() + 1
        grad = lambda out: torch.autograd.grad((out*w).sum(), x)[0]
        assert torch.equal(grad(y), grad(ref))
print('Value-lag output and weighted gradient match per-document oracle; global layer is identity.')
