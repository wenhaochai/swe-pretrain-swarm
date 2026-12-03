# Reading the stagefit pilot

Job 0 asks whether a 12-layer one-pass Inkling trunk can avoid core-block replay at smaller training shapes that fit on every rank. `nanotb/364` chose its checkpoint policy using the largest shape. Stagefit changes the training policy, not the model or scoring code. See `attempt.json` for the submitted archive hash, CPU parity, and official result fields.

Read the pilot in this order:

1. Check the judge's validity fields, actual stage schedule, and setup/fallback logs. `[stagefit] shape=(T, B_local)` prints the maximum probe allocation across ranks, rounded for display. Use `save=True/False` as the admission decision, not a threshold applied to the rounded number. An absent probe line is not a measured rejection. The preflight does not include live optimizer and auxiliary state.
2. For admitted shapes, read `[stagefit ABBA]` with `python3 -I tests/read_abba.py < train.log` from this directory. S1 (16K × 2 local windows) and S2 (32K × 1) both train on 262,144 global tokens per update; do not pool their timings. In each stage-local block the trainer drops the first update and takes the median of seven synchronized max-rank step times. All eight blocks are required for that stage's split/retained ratio. A missing ratio means **not measured**, not a 1.00× result.
3. Report total judge wall time and `dev_bpb_tool_args` separately. Timed arms consume different batches along one trajectory; the single final score cannot attribute a quality change to either arm. `tests/project_wall.py` projects a fixed parent workload, not a new run or BPB. It requires explicit incremental setup cost and excludes the auxiliary-on postfit ratio from auxiliary-off S3 unless explicitly requested as a what-if.

Preflight timing is not training timing. The inherited probe inserts EOS at `T // 2` in each synthetic window, so `doc_boundaries` gives maximum document lengths 8,193 at T=16K and 16,385 at T=32K. At S2, summing `L*(L+1)/2` over probe segments gives 268,451,841 valid query/key pairs per full-attention head versus 536,887,296 for one unbroken 32K window. This counts valid pairs, not executed tiles, HBM usage, or step time. Use actual training blocks to measure speed; no assumption about train or dev document lengths is needed.

The accepted payload is the 320-update pilot, not the analysis scripts in `tests/`. The staged 176-update postfit successor is a separate experiment on the 32K × 2 local shape.
