"""Property test for the byte-span to token-slice transformation."""
import numpy as np

rng = np.random.default_rng(56)
for _ in range(10000):
    lengths = rng.integers(0, 8, size=rng.integers(0, 100))
    ends = np.cumsum(lengths)
    size = int(ends[-1]) if len(ends) else 0
    a, b = sorted(rng.integers(0, size+1, size=2))
    want = (lengths > 0) & (a <= ends-1) & (ends-1 < b)
    got = np.zeros(len(ends), dtype=bool)
    i, j = ends.searchsorted((a, b), side="right")
    got[i:j] = True
    got[lengths == 0] = False
    assert np.array_equal(want, got)
print("10000 inclusive/exclusive boundary tests passed")
