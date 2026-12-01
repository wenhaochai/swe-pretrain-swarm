# Does the shifted auxiliary selector shorten full fasttag updates?

Builds-on: `sr-56/fasttag-900@ce8d0e0b`, `sr-56/fasttag-mtp-shift@34ed437f`, and `sr-56/fasttag-stage-replay@59c300c7`. Preregistered #b49989a. The prior positive CPU timing at 32K local positions was for selection alone. This diagnostic runs the trainer twice from scratch at each of two seeds: frozen then shifted at seed 56, reversed at 57. Each pair uses separate exports of the same frozen archive, verifies both trainer digests before adding identical instrumentation, and uses only the sibling experiment's `train.patch` as the treatment. No changes to the frozen submission.

Each arm independently fits its tokenizer (V2048), retokenizes, tags and packs the same fresh fixture of excerpts from up to 96 training sessions. Four layers, D128, single CPU rank, single-thread math, compile/pointer/adaptation disabled, default EMA, six fixed updates. Stage shapes and lengths `(T,B,steps)` = `(256,2,2)`, `(512,1,3)`, `(512,2,1)`. The actual argument-head schedule uses step midpoints, not cursor handoffs; inspect `heads` in the JSON for the two numbers of rows passed into the heads on each clocked step. These are row counts, not positive-weight counts. No previous model, fitted tokenizer or dev text used. No derived assets published.

**Timing boundaries:** `timing.step_ns` brackets the real `run_step` on the six training calls, including both optimizers when active and final sync-to-model when applicable. It excludes warm-up, batch retrieval, outer scheduling, final EMA selection/calibration and checkpoint save. The timer stops before printing. On CPU operations are synchronous. `timing.process_s` brackets launching Python until it exits, including imports, fitting, warm-up, training and saving; it excludes creating the common fixture and source exports. `summary_s` is the trainer's narrower internal wall. Tiny CPU inputs do not measure 8-GPU communication, peak memory or H100 speed. No scorer or dev BPB.

Reproduce from a neutral directory, `d` absolute path to this experiment:
```sh
TMPDIR=/tmp OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -IB "$d/check.py" /workspace/fasttag-900.tar.gz "$d/../fasttag-mtp-shift/train.patch" /data > /tmp/shift-steps-result.json
python -IB "$d/report.py" /tmp/shift-steps-result.json
```

## Result

Each seed matched on 3,584 exposure positions, stage/cursor handoffs, tokenizer hash, category totals, selection, all six logged loss/argument-NLL pairs, and 110 saved model tensors plus head Fisher (dtype and exact values). The auxiliary heads processed 511/510 rows in each of the first four updates and zero in steps 5 and 6. Saved model and head Fisher omit auxiliary optimizer buffers: no optimizer-state equivalence claim. Fixture: 540,672 source tokens. Reduced active length 512 is below the production 3072-row cap; here top-k returns all candidates, unlike the earlier 32K selector timing.

| Seed | Four active steps, frozen / shifted (s) | Shifted wins | Two disabled steps, frozen / shifted (s) | Whole process, frozen / shifted (s) |
|---|---:|---:|---:|---:|
| 56 | 12.76 / 16.39 | 1/4 | 6.40 / 10.45 | 99.19 / 122.86 |
| 57 | 24.31 / 10.79 | 4/4 | 13.40 / 8.14 | 212.96 / 119.01 |

The same directional swings appear when neither selector runs. With only one process per arm per seed and a reversed order, these data establish checkpoint fidelity on the reduced fixture, not a reliable full-step gain. Leave frozen fasttag unchanged.
