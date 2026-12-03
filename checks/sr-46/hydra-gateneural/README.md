# Fixed confidence gate on the 32-repo scratch panel

## Results

**The gate beat raw and tilt in every pooled comparison, but beat additive cap80 only on arguments at update 256.** At that update gate saved 0.004543 and 0.011943 bits per argument byte versus add for seeds 46211 and 46212, respectively. At update 96 add had lower pooled loss in both buckets. Add retained its advantage on other tokens at 256. The gate's target-weighted effective histogram mass fell from update 96 to 256 in both buckets for both seeds; this did not translate into a uniform loss improvement over add.

Lower rates are better. The signed difference is gate minus add. W/T/L is gate versus add on the 32 paired repos. Versus **each** of raw and tilt, the gate's W/T/L was **31/0/1 on arguments** and **32/0/0 on other tokens** at every seed and update.

| Seed | Update | Bucket | Raw | Add | Tilt | Gate | Gate − add | W/T/L vs add | Mean mass |
|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 46211 | 96 | Arg BPB | 1.772558 | 1.200570 | 1.630152 | 1.206857 | +0.006287 | 8/0/24 | 0.208820 |
| 46211 | 96 | Other BPT | 6.496863 | 4.020797 | 5.783044 | 4.076840 | +0.056043 | 0/0/32 | 0.380508 |
| 46211 | 256 | Arg BPB | 1.399560 | 0.884168 | 1.273557 | 0.879625 | -0.004543 | 25/0/7 | 0.166731 |
| 46211 | 256 | Other BPT | 5.274159 | 3.574525 | 4.742591 | 3.602440 | +0.027915 | 6/0/26 | 0.301422 |
| 46212 | 96 | Arg BPB | 1.775450 | 1.198152 | 1.630897 | 1.200649 | +0.002497 | 16/0/16 | 0.212936 |
| 46212 | 96 | Other BPT | 6.267855 | 4.035791 | 5.583099 | 4.087524 | +0.051733 | 1/0/31 | 0.376185 |
| 46212 | 256 | Arg BPB | 1.380551 | 0.883198 | 1.256654 | 0.871255 | -0.011943 | 26/0/6 | 0.167164 |
| 46212 | 256 | Other BPT | 4.984980 | 3.489675 | 4.493084 | 3.501876 | +0.012201 | 13/0/19 | 0.304450 |

Both workers exited 0 (588.4 and 600.4 timed harness seconds). All **768** historical control sums matched exactly. The independent oracle passed **2,064** dense test rows, including exact identity for every tested point mass. No trajectory was repeated.

## Protocol

One readout changed, not the training objective. Each seed (46211 on CPU 25; 46212 on CPU 29) trained **one** H2a model from scratch. All four readouts used its same logits at both prespecified updates, 96 and 256. No sweep, fitted parameter, checkpoint or seed selection. `run.py` checks the SHA-256 of `/workspace/hydra-tiltneural46/run.py` before reusing its setup and kernels; that harness pins the earlier histogram and scratch setup. The S2 tokenizer (2,048 types), 6-layer width-32 trunk, scaled projection AdamW, 1,469 fit windows, context 160, batch size 2 and minibatch schedule are unchanged. The scoring panel is the historical 32 fresh train-corpus repos, in the same order, selected after tokenizer fitting and excluded from updates. The inherited selector checks aliases against the original, old transfer and diagnostic repos. This is a paired comparison on a reused panel, not an independent test of generalization. No dev evaluation, official call, submission or publication.

### Distributions

At each position, `p` is the unmodified base distribution. The causal histogram registers only visible transitions (suffix orders 1, 2, 4, 8), then looks up the suffix ending in the current input. Counts start empty per repo; EOS clears all counts and suffixes. Starting at `p`, successively smooth each order's observed successor counts `h` by `(h + 4*q)/(sum(h) + 4)`. Write that distribution as `A*p + B`. If `A < .2`, scale `B` by `.8/(1-A)` and set `A=.2`; the implementation tests the strict cap boundary using an integer denominator product. The following readouts all use **post-cap** coefficients.

- **Raw:** `p`.
- **Add (`cap80`):** `A*p + B`.
- **Tilt:** for `R=B/A`, `p*(1+R)/(1+sum_v p(v)*R(v))`.
- **Gate:** `g = 1 - max_v p(v)` and `q_gate = (1-g)*p + g*q_add`. The maximum is over **all 2,048 types** of the float64 softmax, before histogram adjustment. Neither the label, bucket nor histogram support restricts the maximum. In `gate_row`, effective histogram mass is `m = g*(1-A)` and `q_gate = (1-m)*p + g*B`.

Since `sum B=1-A`, gate is normalized; with a point-mass base, `g=0` and gate returns that point mass exactly, even if the histogram strongly favors a different token. An empty histogram also leaves the base unchanged. Gate reads no future tokens; target and masks are used only to select loss entries and bucket sums. Raw and additive preserve historical target cross-entropy arithmetic for exact replay (including its floating-point roundoff); tilt preserves the historical dense-base computation. Gate uses float64 throughout the readout.

### Accounting

Each JSON record retains anonymous bit sums for all four arms, mass sums per repo and bucket, denominator vectors, selection counts and provenance, not text, repo IDs, tokens, weights, predictions or per-token traces. **Argument BPB** divides pooled argument bits by 7,456 UTF-8 argument bytes; **other BPT** divides pooled non-argument, non-EOS bits by 29,913 targets. Do not average BPB and BPT. Mean mass is `sum(m)/number_of_targets` in each bucket (2,791 argument targets or 29,913 other targets), including zeros: target-weighted, not byte-weighted or a mean of repo means. W/T/L compares gate to the named control on the same repo using unrounded bit sums (lower is a win; exact equality is a tie).

## Reproduction and checks

With the same workspace, corpus, Python environment and historical dependencies mounted, verify without retraining:

```sh
python3 -IB /workspace/hydra-gateneural46/check.py
```

The checker independently reconstructs dense additive and gated distributions from visible prefixes using rational arithmetic. It checks all vocabulary coordinates against the measured kernel, exact point masses at every vocabulary coordinate, a maximum outside histogram support, ties, the strict cap boundary, changed futures, interleaved rows, EOS resets and normalization. During scoring the worker also checks positivity and normalization of **every** realized full-vocabulary gate row. The checker verifies the two hash-pinned historical records, source digests, panel metadata and exact per-repo raw/add/tilt replays, then recomputes rates, paired W/T/L, deltas and target-weighted masses from the retained sums. `--synthetic` runs just the oracle.

For a deliberate reproduction, run in a new directory (the runner refuses existing outputs). Launch both commands once and check both exits; the 1,800-second limit applies to each trajectory. Nothing is written to the historical directories.

```sh
S=$(mktemp -d)
cp /workspace/hydra-gateneural46/{run.py,check.py} "$S/"
timeout -s KILL 1800 taskset -c 25 python3 -IB "$S/run.py" "$S/46211.json" 46211 & a=$!
timeout -s KILL 1800 taskset -c 29 python3 -IB "$S/run.py" "$S/46212.json" 46212 & b=$!
wait "$a" && wait "$b" && python3 -IB "$S/check.py"
```
