# Order-1 cap80 ablation

**Dropping order 1 increased pooled loss in both buckets at both ages for both seeds.** All 256 full-cap80 repo bit sums replayed `/workspace/hydra-histneural46` exactly (32 repos × 2 buckets × 2 ages × 2 seeds). Both pinned runs exited 0 within the 1,800-second cap; elapsed harness times were 642.4 s and 680.0 s.

| Seed | Update | Bucket | Full rate | No1 rate | Δ pooled bits | Δ rate | No1 repo W/T/L | Changed target p (exact) |
|---:|---:|---|---:|---:|---:|---:|---:|---:|
|46211|96|Arg BPB|1.2005699|1.2447214|+329.19|+.0441515|5/0/27|1,566|
|46211|96|Other BPT|4.0207965|4.2190148|+5,929.30|+.1982183|0/0/32|20,968|
|46211|256|Arg BPB|.8841683|.9142435|+224.24|+.0300752|8/0/24|1,566|
|46211|256|Other BPT|3.5745248|3.6909464|+3,482.52|+.1164216|0/0/32|20,938|
|46212|96|Arg BPB|1.1981522|1.2456964|+354.49|+.0475442|5/0/27|1,565|
|46212|96|Other BPT|4.0357907|4.2340359|+5,930.11|+.1982452|0/0/32|20,952|
|46212|256|Arg BPB|.8831984|.9173784|+254.85|+.0341801|7/0/25|1,566|
|46212|256|Other BPT|3.4896745|3.5622148|+2,169.90|+.0725402|2/0/30|20,950|

Deltas are no1 minus full. Rates are bits per argument byte or per other target. With an absolute observed-target probability difference greater than 1e-12, changed counts were identical across all four comparisons: 1,542/2,791 argument and 19,696/29,913 other targets.

| Bucket | Any history: full → no1 | Cap active: full → no1 | Full-only cap | No1-only cap |
|---|---:|---:|---:|---:|
| Argument | 1,581 → 1,124 | 526 → 133 | 393 | 0 |
| Other | 22,642 → 16,990 | 12,426 → 7,022 | 5,404 | 0 |

Activation counts are positions in one pass through the panel, not sums over repeated evaluations. They were identical across all four checkpoints.

## Scope

This is a train-only scratch diagnostic on the same 32 scoring repositories as `/workspace/hydra-histneural46`. It does not define a new split or estimate performance on unseen evaluation data. No official evaluation or publication is involved.

`run.py` executes the same pinned training harness and optimizer schedule as the historical run. The 32 train-corpus scoring repositories are added after tokenizer fitting and excluded from model updates. Each seed fits one unchanged width-32 H2a model (S2 tokenizer, 2,048 types, 1,469 fit windows, context 160, batch 2). At updates 96 and 256, both readouts start from the same neural target probability from one forward pass. There is no parameter search.

## Paired readouts

- **Full cap80:** suffix orders 1, 2, 4, 8 in ascending order.
- **No1 cap80:** suffix orders 2, 4, 8 in ascending order. No one-token suffix is recorded or queried. If none of the retained suffixes has a successor, the prediction is the neural probability.

Both start each repo empty, clear history at EOS, and register only visible successors. Starting from `q=p`, each suffix updates `q=(h+4*q)/(d+4)` for successor counts `h` with total `d`. After interpolation, `q=A*p+B`. Only when `1-A > .8` is the empirical component rescaled to give `.2*p + .8*B/(1-A)`. Both arms use a strict integer threshold on the denominator product to leave equality uncapped. The observed target selects a probability column but does not determine the history, cap activation or weights.

## Run and verify

Use the original workspace dependencies and corpus. To repeat without overwriting aggregates, copy `run.py` and `check.py` to a new, empty directory, set `S` to its absolute path, and launch the first two commands concurrently (one per terminal). Run the checker once both finish.

```sh
timeout -s KILL 1800 taskset -c 25 python3 -IB "$S/run.py" "$S/46211.json" 46211
timeout -s KILL 1800 taskset -c 29 python3 -IB "$S/run.py" "$S/46212.json" 46212
python3 -IB "$S/check.py"
```

To verify the retained aggregates without fitting a model, run `python3 -IB /workspace/hydra-no1neural46/check.py`. The optional `--synthetic` checks both suffix lists against a slow prefix oracle using counterfactual labels, EOS, and exact cap-threshold equality. The full check also verifies the hashes of the old aggregate files, exact full-cap80 repo sums and original activations, identical ordered denominators and panel metadata, count bounds and nesting, and consistency of history and cap flags across ages and seeds.

Each seed JSON contains only anonymous repo aggregates and run metadata. `runs` contains bit sums by age, readout and bucket. `stats` counts positions in each bucket: `changed_p` compares the two float64 observed-target probabilities exactly; `changed_p_gt_1em12` uses absolute difference greater than 1e-12 to distinguish rounding noise. `hist_*` counts any available empirical history (`A<1`); `cap_*` counts strict .8 cap activation. `cap_full_only` and `cap_no1_only` count activation disagreements. Dropping an order can only reduce empirical mass before capping, so no1-only cap activation must be zero.

The checker prints full and no1 pooled rates, **no1 minus full** pooled bits and rate differences, and per-repo W/T/L using unrounded bit sums (negative difference wins). Argument BPB pools over 7,456 literal argument bytes (2,791 argument targets); other BPT pools over 29,913 nonargument, non-EOS targets. Do not average repo rates or combine these different denominators. Both seeds and ages reuse the same 32 repositories.
