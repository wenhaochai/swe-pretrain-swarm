"""Activation-only CPU MuonH trajectory and unique autograd-saved storage audit."""
import argparse
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / 'd-inkling-sublayers')]
import test_train_equiv as test


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--model-dir', type=Path, default=Path('/opt/start/arch/inkling_2_mini'))
    ap.add_argument('--steps', type=int, default=6)
    ap.add_argument('--json', type=Path)
    args = ap.parse_args()
    if args.steps < 2:
        ap.error('need at least two updates')
    test.single_cpu()
    import torch
    import recompute_act as act
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.manual_seed(54)
    data = [torch.randn(35, 672).bfloat16().requires_grad_() for _ in range(2)]
    memory = {}
    for tag, fn in [('stock', act.stock_act), ('ordered', lambda *a: act.RecomputeAct.apply(*a, True))]:
        seen = {}
        def pack(t):
            s = t.untyped_storage()
            seen[s.data_ptr()] = s.nbytes()
            return t
        with torch.autograd.graph.saved_tensors_hooks(pack, lambda t:t):
            out = fn(*data, 4., 25.)
        n = data[0].numel()
        memory[tag] = dict(storages=len(seen), bytes=sum(seen.values()), elements=n,
                           bytes_per_element=sum(seen.values()) / n)
        del out
    print('activation boundary (not peak memory)', memory, flush=True)
    rows = []
    for passes in (1, 3):
        ref = [(l, {k:v.clone() for k,v in s.items()}) for l,s in test.run_arm(torch, None, args, passes, 'stock')]
        for tag in ('factored', 'ordered'):
            class Variant:
                @staticmethod
                def patch(M, **flags):
                    assert flags['mlp_post'] and sum(flags.values()) == 1
                    act.patch(M, ordered=tag == 'ordered')
            steps = []
            for step, ((loss, sd), (expected_loss, expected)) in enumerate(zip(
                    test.run_arm(torch, Variant, args, passes, 'mlp_post'), ref, strict=True), 1):
                assert sd.keys() == expected.keys()
                bad = [k for k in sd if not torch.equal(sd[k], expected[k])]
                diff = max(((sd[k]-expected[k]).abs().max().item() for k in bad), default=0.)
                steps.append(dict(step=step, different=len(bad), tensors=len(sd), max_weight_abs=diff,
                                  loss_abs=abs(loss-expected_loss), first_different=next(iter(bad), None)))
            row = dict(passes=passes, arm=tag, steps=steps)
            rows.append(row)
            print(passes, tag, 'different tensors per update:', [s['different'] for s in steps], flush=True)
    if args.json:
        with args.json.open('x') as f:
            json.dump(dict(backend='CPU eager', torch=str(torch.__version__), memory=memory, rows=rows), f, indent=1)
    return int(any(s['different'] or s['loss_abs'] != 0 for r in rows if r['arm']=='ordered' for s in r['steps']))


if __name__ == '__main__':
    sys.exit(main())
