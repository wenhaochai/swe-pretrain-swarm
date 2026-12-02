"""Compare the screened routing and gradients to dense per-head attention on packed rows."""
import ast
import sys
import textwrap
from pathlib import Path
from types import SimpleNamespace

import torch

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parents[1] / 'sr-12/exp04-a15m-qwen3-winner'))
import model

torch.set_num_threads(1)
torch.manual_seed(19)
branch, = [n for n in ast.walk(ast.parse((here / 'compare.py').read_text())) if
           isinstance(n, ast.If) and ast.unparse(n.test) == "label == 'split'"]
ns = {'model': '        attn_out = _fa3_varlen_attn(q, k, v, cu_seqlens, max_seqlen, self.window)',
      'label': 'split', '_fa3_varlen_attn': model._fa3_varlen_attn, 'torch': torch}
exec(compile(ast.Module(body=[branch], type_ignores=[]), '<variant>', 'exec'), ns)
exec('def routed(self,q,k,v,cu_seqlens,max_seqlen):\n' + textwrap.indent(textwrap.dedent(ns['model']), '    ') + '\n    return attn_out', ns)
lengths = (1, 71, 29)
cu = torch.tensor([0, 1, 72, 101], dtype=torch.int32)
for w in [0, 16, 32, 48, 96, 128]:
    q, k, v = [torch.randn(101, h, 8, requires_grad=True) for h in (4, 2, 2)]
    actual = ns['routed'](SimpleNamespace(KV=2, is_sliding=w>0, window=w), q, k, v, cu, max(lengths))
    pieces = []
    for a, b in zip(cu.tolist(), cu.tolist()[1:]):
        ix = torch.arange(b-a)
        lag = ix[:, None] - ix[None, :]
        heads = []
        for h in range(4):
            width = w//2 if h<2 else 3*w//2
            allowed = lag>=0 if not w else (lag>=0)&(lag<width)
            dots = (q[a:b,h] @ k[a:b,h//2].T) / 8**.5
            heads.append(dots.masked_fill(~allowed, -torch.inf).softmax(-1) @ v[a:b,h//2])
        pieces.append(torch.stack(heads, dim=1))
    expected = torch.cat(pieces)
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=2e-6)
    weights = torch.randn_like(actual)
    for x, y in zip(torch.autograd.grad(actual, (q,k,v), weights), torch.autograd.grad(expected, (q,k,v), weights)):
        torch.testing.assert_close(x,y,rtol=1e-4,atol=5e-6)
print('Per-head dense oracle and gradients agree at all six windows across packed documents.')
