"""Offline lexical partition, full-probability, routed-gradient and public tokenizer checks."""
from pathlib import Path
import sys

import numpy as np
import torch
from tokenizers import Tokenizer

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent / 'recipe'))
import adaptive as A


def oracle(counts, short, block, words):
    freq = sorted(range(len(counts)), key=lambda i: (-int(counts[i]), i))
    head, tail = freq[:short], freq[short:]
    if words is not None:
        rank = {i: k for k, i in enumerate(tail)}
        tail.sort(key=lambda i: (rank[i] // (4 * block), words[i], rank[i]))
    return head, [tail[k:k + block] for k in range(0, len(tail), block)]


def dense_reference(h, w, mass, head, groups):
    # Build the categorical tree from explicit token IDs, not production ordinal/bias.
    root_mass = torch.cat([mass[head], *[mass[g].sum().view(1) for g in groups]])
    n = len(root_mass)
    root = (h @ w[:n].T + root_mass.log()).log_softmax(1)
    columns = dict(zip(head, root[:, :len(head)].unbind(1)))
    for k, group in enumerate(groups):
        local = (h @ w[n:n+len(group)].T + mass[group].log()).log_softmax(1)
        columns.update(zip(group, (root[:, len(head)+k, None] + local).unbind(1)))
        n += len(group)
    return torch.stack([columns[i] for i in range(len(mass))], dim=1)


def check_case(counts, short, block, words):
    v = len(counts)
    mass = torch.tensor(counts, dtype=torch.float64) + 0.25
    prior_lp = (mass / mass.sum()).log()
    zeros = []
    for key in (None, words):
        head, groups = oracle(counts, short, block, key)
        ix, bias, ng = A.layout(counts, short, block, spellings=key)
        assert ix.argsort().tolist() == head + [i for g in groups for i in g]
        assert ng == len(groups)
        h = torch.randn(v, 5, requires_grad=True)
        w = torch.randn(v+ng, 5, requires_grad=True)
        lp = A.log_probs(h, w, bias, ix, short, block)
        ref = dense_reference(h.double(), w.double(), mass, head, groups)
        torch.testing.assert_close(lp.double(), ref, atol=3e-6, rtol=0)
        torch.testing.assert_close(lp.logsumexp(1), torch.zeros(v), atol=7e-7, rtol=0)
        zero = A.log_probs(torch.zeros_like(h[:1]), w, bias, ix, short, block)[0]
        torch.testing.assert_close(zero.double(), prior_lp, atol=1e-6, rtol=0)
        zeros.append(zero)

        target = torch.randperm(v)
        mask = torch.ones(v); mask[1::5] = 0
        objective = -(ref[torch.arange(v), target] * mask).sum() / mask.sum()
        dh, dw = torch.autograd.grad(objective, (h, w))
        side = torch.full_like(w, float('nan'))
        loss = A.RoutedCE.apply(h, w, target, mask, 3, side, bias, ix, short, block)
        actual_dh, = torch.autograd.grad(loss, h)
        torch.testing.assert_close(loss.double(), objective, atol=3e-6, rtol=0)
        torch.testing.assert_close(actual_dh, dh, atol=2e-7, rtol=1e-5)
        torch.testing.assert_close(side, dw, atol=2e-7, rtol=1e-5)
    torch.testing.assert_close(*zeros, atol=1e-6, rtol=0)


def verify():
    torch.manual_seed(42); torch.set_num_threads(1)
    # Count ties at the shortlist boundary, zero masses before smoothing, spelling
    # ties, raw Unicode variants, multiple frequency bands and a partial final group.
    counts = np.random.default_rng(19).integers(0, 5, size=37)
    words = (['a', '', 'A', 'Ġa', 'a', 'é', 'é'] * 6)[:len(counts)]
    head, groups = oracle(counts, 5, 3, words)
    _, baseline = oracle(counts, 5, 3, None)
    assert {frozenset(g) for g in groups} != {frozenset(g) for g in baseline}
    check_case(counts, len(head), 3, words)
    check_case(np.zeros(5, dtype=np.int64), 8, 2, words[:5])  # shortlist covers vocab

    tok = Tokenizer.from_file('/data/tokenizer/tokenizer.json')
    vocab = tok.get_vocab(with_added_tokens=True)
    size = max(vocab.values()) + 1
    expected = [''] * (size + 2)  # include two native IDs absent from the tokenizer
    for spelling, token_id in vocab.items():
        expected[token_id] = spelling
    assert A.token_spellings(tok, len(expected)) == expected
    print(f'PASS: lexical membership, full log probabilities, prior, routed loss and gradients; {size} public tokenizer IDs plus two missing IDs')


if __name__ == '__main__':
    verify()
