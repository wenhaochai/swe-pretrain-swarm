## Paired controls on reduced training model

Local CPU, seed 0, source `2faf7c7`. Use the `SMOKE.md` command with `--max_steps 16 --batch 3 --dyn_holdout_docs 48 --dyn_eval 0 --log_every 4`; two OpenMP threads and one OpenBLAS thread. 480 retokenized training sessions (269 failed, 211 resolved), 48 reserved. Probe runs before pointer fitting: same base trunk, same center crops, different requested controls. No dev sessions or GPU metrics.

| Recorded outcome | Token bytes | Targets | Requested +1 | Neutral | Requested −1 |
|---|---:|---:|---:|---:|---:|
| Failed | 2,823 | 1,437 | 4.631513 | 4.632330 | 4.642691 |
| Resolved | 1,181 | 581 | 4.534748 | 4.532639 | 4.536842 |

Pooled +1 minus neutral was +0.000046 bits/token-byte (lower is better). The expected interaction would favor −1 on failed sessions and +1 on resolved ones. Neither happened against neutral. This verifies both groups reached the paired diagnostic; it is not a useful basis for selecting a control on the production model. No change to the submitted scorer.
