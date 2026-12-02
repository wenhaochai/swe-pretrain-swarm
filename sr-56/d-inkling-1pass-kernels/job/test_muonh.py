"""Independent comparison to the unmodified Inkling trainer, on CPU or CUDA.

python test_muonh.py [--device cuda] [--reference /path/to/stock/train.py]
TRITON_INTERPRET=1 python test_muonh.py  # also exercise both fused epilogues
"""
import argparse
import copy
import importlib.util
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import torch
from torch import nn


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


fast = _load('inkling_muonh_fast', Path(__file__).with_name('inkling_muonh_fast.py'))


def exact(a, b):
    if isinstance(a, (list, tuple)):
        for x, y in zip(a, b, strict=True):
            exact(x, y)
    elif isinstance(a, dict):
        assert a.keys() == b.keys()
        for k in a:
            exact(a[k], b[k])
    elif isinstance(a, torch.Tensor):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
    else:
        assert a == b


def run(device, reference):
    sys.path.insert(0, str(reference.parent))
    stock = _load('stock_muonh_train', reference)
    recipe = SimpleNamespace(**vars(stock))
    cls = fast.patch_muonh(recipe)
    assert fast.patch_muonh(recipe) is cls and cls is not stock.MuonH
    torch.manual_seed(56)
    for dtype in (torch.float32, torch.bfloat16):
        for b, r, c in ((1, 1, 1), (5, 9, 9), (3, 16, 513), (4, 128, 512)):
            g = torch.randn(b, r, c, device=device, dtype=dtype)
            g[0].zero_()
            for x in (g, g[..., ::2]):
                for n in (0, 1, 5):
                    exact(fast.newton_schulz(x, n, 2e-5), stock.newton_schulz(x, n, 2e-5))

    if device == 'cuda' or os.getenv('TRITON_INTERPRET') == '1':
        assert fast.triton is not None
        x = torch.randn(513, device=device)
        for a, b in ((-4.775, 2.0315), (3.4445, 1.)):
            y = torch.randn_like(x)
            expected = a*x + b*y
            exact(fast._combine(x, y, a, b), expected)

    model = nn.Module()
    model.layers = nn.ModuleList([nn.ParameterList([nn.Parameter(torch.randn(*s)) for s in
                                  ((5, 8), (8, 5), (8, 8), (7, 12), (3, 2, 4))]) for _ in range(2)])
    model.embed = nn.Embedding(16, 8)
    model.lm_head = nn.Linear(8, 16, bias=False)
    model.to(device)
    clone = copy.deepcopy(model)
    ref, opt = stock.MuonH(model), cls(clone)
    all_p, all_b, groups = ref.muon, ref.buf, ref.groups
    for step in range(6):
        # All active, mixed None with nonzero old momentum, all inactive, then reactivation.
        active = [i for i in range(len(all_p)) if step != 2 and (step != 1 or i in (0, 2, 5))]
        for p, q in zip(model.parameters(), clone.parameters(), strict=True):
            p.grad = torch.randn_like(p)
            q.grad = p.grad.clone()
        for i, (p, q) in enumerate(zip(all_p, opt.muon, strict=True)):
            if i not in active:
                p.grad = q.grad = None
            elif i == 2 and step == 1:
                p.grad.zero_(); q.grad.zero_()
        inactive = [(opt.muon[i], opt.muon[i].clone(), opt.buf[i], opt.buf[i].clone())
                    for i in range(len(all_p)) if i not in active]
        # Stock assumes all grads exist. For mixed steps run its *unmodified*
        # step on the active subset. For all-inactive use a dummy zero matrix.
        if active:
            ref.muon = [all_p[i] for i in active]
            ref.buf = [all_b[i] for i in active]
            ref.groups = {k: [active.index(i) for i in ids if i in active] for k, ids in groups.items()
                          if any(i in active for i in ids)}
        else:
            p = torch.zeros(1, 1, device=device); p.grad = torch.zeros_like(p)
            ref.muon, ref.buf, ref.groups = [p], [torch.zeros_like(p)], {(1, 1): [0]}
        # Stock Adam clipping also assumes all grads exist.
        adam = ref.adam_params
        if step == 1:
            adam[-1].grad = opt.adam_params[-1].grad = None
            ref.adam_params = adam[:-1]
        waits = []
        lr = .0 if step == 0 else .02
        expected = ref.step(lr, .008)
        actual = opt.step(lr, .008, waits.append)
        assert waits == ['muon', 'head', 'adam']
        ref.muon, ref.buf, ref.groups, ref.adam_params = all_p, all_b, groups, adam
        exact(actual, expected)
        exact(clone.state_dict(), model.state_dict())
        exact(opt.state_dict(), ref.state_dict())
        for p, p0, b, b0 in inactive:
            exact(p, p0); exact(b, b0)
        if step == 3:
            # Resume from the stock optimizer checkpoint with independent state.
            opt = cls(clone)
            opt.load_state_dict(copy.deepcopy(ref.state_dict()))
    print(f'{device}: NS FP32/BF16 and six full optimizer steps match stock exactly; '
          'inactive state, callback order and checkpoint resume passed.')


def test_muonh():
    torch.set_num_threads(1)
    run('cpu', Path('/opt/start/arch/inkling_2_mini/train.py'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cpu')
    parser.add_argument('--reference', type=Path, default=Path('/opt/start/arch/inkling_2_mini/train.py'))
    args = parser.parse_args(); torch.set_num_threads(1)
    run(args.device, args.reference.resolve())
