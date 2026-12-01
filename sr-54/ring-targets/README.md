# Direct writes of training targets into owned ring slots

Parent `sr-54/source-decode@e02908f`; issue `700bc56`. The original `StageLoader` uses three NumPy rolls, constructs a boundary mask, then copies the target, category and validity arrays into its ring. `recipe/ring_targets.py:fill_targets` shifts each row directly into the slot's disjoint output views. The last target and category wrap to column zero as before; the last validity flag is always false. Interior validity checks the next eligibility and that both current and next tokens differ from EOS. Slot ownership, free-queue recycling, CUDA event waits, input assembly, data order and scorer are untouched. No cache or retained references.

**Recommendation: don't replace the queued or staged recipe on these timings.** At two rows × 32768, isolated target creation plus slot writes took **896.5 → 168.1 µs** median (ten alternating pairs of 64 calls; parent includes three copies). The full CPU loader did not show a consistent gain:

| Context | Parent / candidate median rank-local batches/s | Median paired speed ratio | Faster pairs |
|---|---:|---:|---:|
| 16384 | 567.4 / 656.7 | 1.004× | 4/8 |
| 32768 | 374.3 / 365.2 | 1.022× | 4/8 |

Each pair drained 128 complete batches through the actual depth-four producer/consumer, including CPU tensor clones and new epoch scheduling after rollover. Arm order alternated and the rank slice rotated. Rate medians and paired ratios describe different summaries; neither is a GPU step rate. Initial fitting, first epoch construction and ring allocation were outside the timer. No GPU pin/H2D or optimizer in that benchmark.

Built a fresh V4096 tokenizer and tagged 128 regularly spaced whole train sessions (7,478,586 tokens). Separate verification crossed slot reuse and epoch rollover on rank slices 0 and 7 at both contexts: entire returned payload stream hashes matched (IDs, cumulative lengths, max length, positions, document mask, targets, categories and validity), 512 matched batches per arm. Independent tests compare all three outputs to the reference at T=1, 2, 17, 4096 and 32768, including EOS at row boundaries and absent EOS. The regular trainer test uses real fused preprocessing, not the benchmark's fixed selection.

```
OMP_NUM_THREADS=1 RAYON_NUM_THREADS=2 python3 -I bench.py ../source-decode/recipe
python3 -I equal_steps.py ../source-decode/recipe /tmp/new-ring-ab
```

Two independently initialized fresh trainers, 2 × 256, D64, 16 updates: fitted tokenizer bytes, all 16 logged losses (last CE 6.4848) and all 62 final tensors matched. Reported 0.140 vs 1.586 steps/s in a single sequential CPU pair on the shared host. This was an equivalence test: the rates were not counterbalanced and do not establish a training speedup.

Only `recipe/*.py` are packaged; no tokenizer, training arrays or diagnostic weights. No dev BPB or H100 result.
