"""Local full-width CPU check; instantiate comparators sequentially to limit memory."""
import importlib.util
from pathlib import Path
import sys

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE/'recipe'))


def run(path, rows, picks):
    spec = importlib.util.spec_from_file_location('variant', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    torch.manual_seed(877)
    net = module.Net(dict(dim=512, heads=8, layers=8, inter=1536, vocab=32768, context=32768))
    # Frozen common weights still propagate derivatives to gates in earlier blocks.
    for name, p in net.named_parameters():
        p.requires_grad_(name.endswith('head_gate'))
    with torch.no_grad():
        logits = net.head(net.hidden(rows[:, :-3]))
    loss = net(rows, picks)
    loss.backward()
    return logits, loss.detach(), [b.head_gate.grad.clone() for b in net.blocks]


def main():
    torch.set_num_threads(2)
    rows = torch.randint(32768, (2, 35), generator=torch.Generator().manual_seed(881))
    picks = torch.arange(0, 32, 4).expand(2, -1)
    a, la, ga = run(HERE.parent/'gain-gate-transfer/recipe/model.py', rows, picks)
    b, lb, gb = run(HERE/'recipe/model.py', rows, picks)
    assert torch.equal(a, b) and torch.equal(la, lb)
    for independent, shared in zip(ga, gb, strict=True):
        assert independent.shape == (8, 512) and shared.shape == (1, 512)
        assert shared.norm() > 0
        torch.testing.assert_close(independent.sum(0, keepdim=True), shared, atol=1e-7, rtol=1e-4)
    print('Exact initial logits and loss; largest gate gradient sum error:',
          max((i.sum(0) - s[0]).abs().max().item() for i, s in zip(ga, gb)))


if __name__ == '__main__':
    main()
