# Does compacting fasttag's zero-weight auxiliary rows preserve the optimizer update?

Builds-on: `sr-56/fasttag-mtp-occupancy@c2f1b69d` and frozen `sr-56/fasttag-900@ce8d0e0b`. Preregistered #046c341. The earlier train audit found zero-weight rows within the local cap; it did not test gradients. Here we remove only rows whose **already selected** weight is zero. Positive target identities and their relative order, the original unrecompacted weight denominator and both horizon coefficients stay fixed. No pooling across ranks. The empty case still executes the empty adapter/autograd path, giving explicit zero gradients rather than `None`; the optimizer is not skipped.

Two seeds, V512/D64, K3072 per horizon, synthetic hidden states/targets/selection weights, unchanged `ToolCallMTPAdapter`, actual CPU FP32 fallback in `FusedDenseBF16CE` (detached embedding and output matrix), ordinary CPU AdamW. Eight updates per seed. Two arms follow independent trajectories; an extra compact arm starts each step from a freshly copied **original** adapter and AdamW state, separating effects of shape on this step from inherited differences. Cases with full occupancy and zero occupancy were exact at matched state. On every one of the ten partial-occupancy matched steps, hidden-input gradients were exact but all ten adapter parameter-gradient tensors differed. On the first partial step (1,279 positive rows per horizon):

| Seed | Different adapter gradient entries | Max abs gradient delta | Different post-AdamW parameters (entries) | Max abs parameter delta |
|---|---:|---:|---:|---:|
| 56 | 45,010 | 4.66e-10 | 4,702 | 1.77e-8 |
| 57 | 44,995 | 4.66e-10 | 4,824 | 1.19e-7 |

Both seeds already differed in AdamW moments. Maximum parameter differences after eight independently evolved steps: 5.96e-8 and 1.53e-7. Differences are small; this rejects **bitwise equal updates**, not equivalent quality. A zero-weight term can be removed in exact arithmetic while a change in matrix/reduction shapes still changes floating-point results. No kernel-level attribution, trunk training, device timing, distributed denominator simulation or dev score. Keep the frozen implementation; any future compact arm requires its own quality comparison, not an equivalence label. Raw walls cover only the adapter substep and are not used for a speed claim.

Reproduce outside the export: `TMPDIR=/tmp NANOTB_ROOT=/task OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -IB /path/to/check.py /path/to/frozen/fasttag`. The script verifies both relevant source hashes; no checkpoints or derived assets included.
