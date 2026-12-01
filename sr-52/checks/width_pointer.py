"""CPU-only synthetic check. Run with python -I and the recipe's pointer.py path."""
import runpy
import sys

import torch


def check(pointer_path):
    pointer_cls = runpy.run_path(pointer_path)['SessionPointer']
    torch.set_num_threads(1)
    torch.manual_seed(52)
    vocab, d, length = 73, 64, 257
    v = torch.arange(vocab)
    pointer = pointer_cls(d, v // 2, torch.stack((v, v // 2, (v + 3) % vocab)))
    ids = torch.randint(4, vocab, (length,))
    ids[101] = 3
    h = torch.randn(length, d).bfloat16()
    lm = torch.randn(length, vocab)
    pos = torch.arange(102, length - 1)
    y = ids[pos + 1]
    with torch.no_grad():
        pointer.mix[-1].weight.normal_(0, .06)
        pointer.controls[-1].weight.normal_(0, .06)
    state = pointer.prepare(ids, h, 3)
    target_loss, _ = pointer(ids, h, pos, lm[pos], state, y)
    lp = pointer(ids, h, pos, lm[pos], state)
    full_loss = -lp.gather(1, y[:, None])[:, 0]
    params = tuple(pointer.parameters())
    a = torch.autograd.grad(target_loss.mean(), params, retain_graph=True)
    b = torch.autograd.grad(full_loss.mean(), params)
    with torch.no_grad():
        ix, hx = ids[102:], h[102:]
        solo = pointer(ix, hx, pos - 102, lm[pos], pointer.prepare(ix, hx, 3))
        errors = {'target_nll': (target_loss - full_loss).abs().max().item(),
                  'parameter_grad': max((x - z).abs().max().item() for x, z in zip(a, b)),
                  'prior_doc': (lp - solo).abs().max().item()}
    print(len(pos), errors)
    assert all(e < 1e-5 for e in errors.values())


if __name__ == '__main__':
    check(sys.argv[1])
