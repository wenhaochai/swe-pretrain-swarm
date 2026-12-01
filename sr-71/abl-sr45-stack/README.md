# sr-71/abl-sr45-stack: leave-one-out ablation of sr-45/scaled-pointer-stack@c63d73f

Builds-on: sr-45/scaled-pointer-stack@c63d73f

There are four arms, all with seed 0 and `--train_seconds 630`. Each arm uses sr-45's code with only two argument defaults changed:
- `--use_pointer` (P): the SessionPointer fit and its scoring.
- `--use_bonus` (R): the rendered-source residual calibration.

`model.load()` skips `pointer.pt` when it is absent. The tracking issue is #0db7f8c.

| arm | P | R |
|---|---|---|
| full | 1 | 1 |
| nobonus | 1 | 0 |
| noptr | 0 | 1 |
| static | 0 | 0 |
