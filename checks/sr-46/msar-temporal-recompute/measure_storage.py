"""Measure storage retained by a single fp32 write's forward for its backward."""
import torch
from torch.autograd.graph import saved_tensors_hooks

from temporal_write import KS, recompute, reference


def measure(fn, x, ids, ws):
    def key(t):
        return (t.device, t.untyped_storage().data_ptr())

    labels = {key(x): 'raw', key(ids): 'segment', **{key(w): 'taps' for w in ws}}
    unique = {}
    calls = 0

    def pack(t):
        nonlocal calls
        calls += 1
        label = labels.get(key(t), 'shift' if t.shape == x.shape else 'aux')
        unique[key(t)] = label, t.untyped_storage().nbytes()
        return t.detach()  # preserve the storage, not its grad_fn

    with saved_tensors_hooks(pack, lambda t: t):
        y = fn(x, ids, *ws)
    torch.autograd.grad(y, (x, *ws), torch.ones_like(y))
    totals = {label: sum(n for kind, n in unique.values() if kind == label)
              for label in ('raw', 'segment', 'taps', 'shift', 'aux')}
    shifts = sum(kind == 'shift' for kind, _ in unique.values())
    print(fn.__name__, f'pack_calls={calls} unique={len(unique)} full_shifts={shifts}',
          totals, f'non_raw={sum(totals.values())-totals["raw"]} total={sum(totals.values())}')
    assert shifts == (sum(k-1 for k in KS) if fn is reference else 0)
    if fn is recompute:
        assert len(unique) == 5 and totals['raw'] == x.numel()*x.element_size()


if __name__ == '__main__':
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.manual_seed(46)
    print('torch', torch.__version__, 'CPU, fp32; all storage counts in bytes')
    for n, d in ((256, 80), (1024, 512)):
        x = torch.randn(n, d, requires_grad=True)
        ids = torch.arange(n) // 37
        ws = [torch.randn(k, 1, d, requires_grad=True) for k in KS]
        print(f'N={n} D={d}')
        for fn in (reference, recompute):
            measure(fn, x, ids, ws)
