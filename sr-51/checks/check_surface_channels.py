"""Train-data-free regression test. Pass the trusted fast-surface source directory."""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(sys.argv[1]).resolve()))
from lexical import embed, surface_rows

pieces = [b'', b'A10', b' a10', b'a11', b'A10tail', b'tail', b'  !', b'!', b'<mark>']
canon = list(range(len(pieces)))
canon[6] = 7
rows = surface_rows(pieces, canon, specials=(8,))
assert rows[0].tolist() == [0] * 3 and rows[8].tolist() == [8] * 3
assert rows[1].tolist() == rows[2].tolist()
assert rows[1, 0] != rows[3, 0] and rows[1, 1:].tolist() == rows[3, 1:].tolist()
assert rows[4, 1] == rows[1, 1] and rows[4, 2] == rows[5, 2]
assert rows[6].tolist() == rows[7].tolist()

torch.manual_seed(51)
ids = torch.tensor([[1, 2, 4, 6], [3, 1, 7, 8]])
for d in (8, 17, 64):
    w = torch.randn(len(pieces), d, dtype=torch.float64, requires_grad=True)
    ref = w.detach().clone().requires_grad_()
    # Independently materialize each column via its assigned source row.
    exact = torch.arange(len(pieces))
    table = torch.stack([ref[(exact if j < d//2 else rows[:, 0] if j < 3*d//4
                              else rows[:, 1] if j < 7*d//8 else rows[:, 2]), j]
                         for j in range(d)], dim=1)
    actual = embed(ids, w, rows)
    assert torch.equal(actual, table[ids])
    dy = torch.randn_like(actual)
    actual.backward(dy)
    table[ids].backward(dy)
    torch.testing.assert_close(w.grad, ref.grad, atol=1e-12, rtol=1e-12)
print('PASS: row families, private specials, materialization and backward for widths 8, 17, 64')
