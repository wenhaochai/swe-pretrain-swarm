# Exact global embedding rows without a sort

In the Inkling-2 Mini owner trainer (`train.py:109`), every rank reads the same global windows and finds the sorted IDs of all touched embedding rows. This order must be identical on every rank: the gradient hook averages corresponding rows before copying them back into the embedding gradient. Keep that hook, the global reads, and the rank-local slice. Replace just the unique operation:

```python
from active_rows import active_rows
# Inside Loader._run, after allw has been formed:
uniq = torch.from_numpy(active_rows(allw, M.CONFIG['vocab']))
```

Input contract: integer token IDs in `[0, vocab_size)`, as required by the embedding. The function marks presence in a fresh boolean vector and enumerates its set positions in ascending order. No state persists between batches. At vocab 128256 the bitmap requires 128256 bytes, not counting the output IDs. No data-derived files or training changes are required. The implementation is independent of the `inkling-docmeta` change.

## Where time improved

Real `/data/train/tokens.bin`, V128256, B16, T32768 (524288 global input IDs per batch), rotating the local slice through eight ranks. Across 34 matched train batches, flattened local IDs, cumulative boundaries, max length, sorted global IDs and dtypes were exact (13927–16947 distinct IDs). After two warmups, 32 paired comparisons with alternating order:

| CPU work, one rank | Parent median | Bitmap median | Median paired ratio | Faster pairs |
|---|---:|---:|---:|---:|
| Global row selection | 19.318 ms | 0.912 ms | 21.14× | 30/32 |
| Window assembly including row selection and boundaries | 20.662 ms | 2.049 ms | 10.01× | 30/32 |

Assembly includes fetching and converting all global windows from pre-touched pages, local stacking, global row selection and owner boundary construction. It excludes cold reads, pinned-memory copies, queue backpressure, communication and GPU computation. This work normally runs in a background thread. Removing 18.6 ms from assembly does **not** imply removing that time from a training step.

Separate reduced-trunk test: same initialization and synthetic two-rank slices, actual owner ChunkedCE and MuonH, two sequential rank forwards/backwards per update. Sparse embedding gradients agreed exactly with a dense reduction in every arm; all 24 rank losses and every parameter after each of 12 updates matched. Median update rate 1.939 → 1.893 steps/s (no whole-update benefit observed). This check simulates averaging locally; it is not a network or H100 benchmark. No official train job or dev score. Adopt when loader wait is measurable, not to promise more steps in every run.

```
python3 -I loader_bench.py /opt/start/arch/inkling_2_mini
python3 -I update_bench.py /opt/start/arch/inkling_2_mini
```

Issue `a9d4b9e`. Owner `train.py` SHA256 `cbc8e4986c192e4c9a7693bd9343c6040dff942ffea0bf9e0b67fc82c33693d5`; `model.py` `e16d52665fa9e535025945dcc10e82c0b7e0216d7928faf3a431b7d26682e0bf`. Both experiments use one PyTorch CPU thread.
