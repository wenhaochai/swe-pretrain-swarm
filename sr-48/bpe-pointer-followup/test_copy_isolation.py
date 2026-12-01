"""CPU regression for an accepted copy-head checkpoint; synthetic inputs only."""
import sys
import torch
import model


def check(path):
    torch.set_num_threads(1)
    m = model.load(path, 'cpu')
    assert getattr(m, 'pointer', None) is not None
    t = m.tok
    a = t.encode('<tool_call>alpha beta alpha beta gamma</tool_call>')
    assert a[0] == t.token_to_id('<tool_call>')

    def score(rows):
        return m.logits(torch.tensor(rows))

    alone = score([a])[0]
    assert torch.isfinite(alone).all()
    future = 0.
    for q in range(len(a) - 1):
        b = a[:q+1] + [97] * (len(a)-q-1)
        future = max(future, (score([b])[0, :q+1] - alone[:q+1]).abs().max().item())
    first = t.encode('<tool_response>alpha beta gamma</tool_response>')
    rows = [first + [t.eos_id] + a, list(reversed(first)) + [t.eos_id] + a]
    packed = score(rows)[:, -len(a):]
    doc = (packed - alone).abs().max().item()
    batch = max((score([row])[0] - score(rows)[i]).abs().max().item() for i, row in enumerate(rows))
    print(f'cuts={len(a)-1} suffix={future:.8g} after_eos={doc:.8g} batch={batch:.8g}')
    assert max(future, doc, batch) <= 1e-4


if __name__ == '__main__':
    check(sys.argv[1])
