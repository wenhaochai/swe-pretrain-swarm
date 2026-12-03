# Mean-one token gate for the H2a S2 residual at update 256

## Result: gating did not reduce the other-token penalty

Both seeds completed; all **168** reference bit sums replayed exactly (2 seeds × 3 controls × 14 repositories × 2 buckets). At 128 windows the gate modestly improved pooled argument loss versus the same unconditional residual for both seeds. At 32 windows the sign differed by seed. Despite applying a lower average scale to other tokens, the gate slightly **increased** pooled other-token loss versus the unconditional residual in all four fits. All corrected arms lost to raw on other tokens on every repository.

Pooled rates and paired differences; negative is better. Parentheses give strict repository wins out of 14 for the indicated difference. No ties.

| Seed | Windows | Bucket (unit) | Raw | Full | Gate | Full − raw (wins) | Gate − raw (wins) | Gate − full (wins) |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| 46211 | 32 | arg (bits/byte) | 1.757172 | 1.740481 | 1.738999 | -0.016692 (11) | -0.018174 (10) | -0.001482 (9) |
| 46211 | 32 | other (bits/token) | 5.445062 | 5.512249 | 5.513157 | +0.067187 (0) | +0.068096 (0) | +0.000908 (5) |
| 46211 | 128 | arg (bits/byte) | 1.757172 | 1.726173 | 1.722565 | -0.031000 (14) | -0.034607 (14) | -0.003607 (9) |
| 46211 | 128 | other (bits/token) | 5.445062 | 5.581717 | 5.586273 | +0.136655 (0) | +0.141211 (0) | +0.004556 (6) |
| 46212 | 32 | arg (bits/byte) | 1.719421 | 1.707676 | 1.709067 | -0.011746 (11) | -0.010355 (11) | +0.001391 (9) |
| 46212 | 32 | other (bits/token) | 5.264479 | 5.333582 | 5.339003 | +0.069104 (0) | +0.074524 (0) | +0.005421 (2) |
| 46212 | 128 | arg (bits/byte) | 1.719421 | 1.694828 | 1.694431 | -0.024593 (13) | -0.024990 (11) | -0.000397 (8) |
| 46212 | 128 | other (bits/token) | 5.264479 | 5.409973 | 5.415668 | +0.145495 (0) | +0.151190 (0) | +0.005695 (3) |

## Where the gate put weight

The applied scale `g[x]/c` has mean one on valid fit positions, not on either check bucket. The distributions are identical across seeds because they depend on the shared draw, not on model weights. At 32 windows, 1,247/5,056 valid fit positions were argument targets (`p=0.246638`, `c=0.243719`; 762/2,048 predictor IDs seen). At 128 windows the counts were 5,691/20,224 (`p=0.281398`, `c=0.276548`; 1,209 IDs seen).

| Windows | Positions | Count | Unseen occurrences | Mean | Min | P10 | Median | P90 | Max |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 32 | fit_valid | 5,056 | 0 | 1.000 | 0.116 | 0.261 | 0.852 | 2.078 | 3.265 |
| 32 | check_arg | 1,562 | 85 | 1.804 | 0.279 | 0.852 | 1.606 | 2.867 | 3.265 |
| 32 | check_other | 12,746 | 1,481 | 0.831 | 0.116 | 0.279 | 0.771 | 1.417 | 3.195 |
| 128 | fit_valid | 20,224 | 0 | 1.000 | 0.033 | 0.090 | 0.871 | 2.426 | 3.388 |
| 128 | check_arg | 1,562 | 22 | 1.971 | 0.090 | 1.085 | 1.808 | 3.270 | 3.388 |
| 128 | check_other | 12,746 | 445 | 0.759 | 0.033 | 0.095 | 0.678 | 1.540 | 3.160 |

## Design and verification

Two scratch training trajectories, four fitted readouts per trajectory, one shared raw baseline. Seeds 46211 and 46212 ran 256 updates on CPUs 25 and 29 respectively. Each update saw two 160-position windows (81,920 optimizer positions per seed). The SHA-256-pinned fitbudget46 runner supplies the initialization, optimizer schedule, updates and calibration order; its checker validates the pinned reference aggregate. No weights are loaded. The S2 fit and check panels both come from `/data/train`, partitioned by repository. No `/data/dev`, scheduler, or publication.

The pinned draw selects 128 of 1,469 fit windows (NumPy seed 9327), permutes that set with seed 20261202, then takes the first 32 or all 128. Each subset is sorted **after** selection to preserve the reference reduction order. Evaluating each budget independently costs 5,120 or 20,480 fit forward positions (25,600 per seed for this study). The gate requires counts from the same windows, not another model fit or forward pass.

For each subset, `r = 0.5 * log((O+1)/(E+1))`, with observed next-token counts `O` and summed raw model probabilities `E` over the `weight == 1` positions. On that same subset count `n[u]` at predictors `x == u` whose target has `weight > 0`, and `a[u]` at those whose target has `weight == 1`. Estimate `p = sum(a)/sum(n)`, `g[u] = (a[u] + 16*p)/(n[u] + 16)`. The denominator `c` is the **occurrence-weighted** mean of `g[x]` on valid fit predictors, not a vocabulary mean, held-out mean, or `p`. Unseen IDs receive `g=p`. Compute `g` and `c` in float64; apply `r` and `g/c` in float32. The applied scale is not clipped at one.

The readouts are `z` (raw), `z+r` (full), and `z+(g[x]/c)*r` (gate). Gate lookup uses the current, already-visible predictor only. Scales are frozen before check scoring; check masks only partition loss sums and describe the gate distributions **after** the offsets are computed. For each of the four fitted maps, runtime probes compare corrections exactly for all 19 prefixes of an EOS-containing trace, after replacing future inputs, after changing and removing pre-EOS history, and upon repeat application after an unrelated call. These checks concern the correction, not a claim that the trunk ignores context.

Each of 14 held-out repositories contributes one paired sum per arm in each bucket. Pool argument loss over **3,924 bytes** (1,562 argument targets) and other loss over **12,746 nonargument, non-EOS tokens**. A win is strictly fewer bits on the same repository and bucket. Raw, full32 and full128 are checked for exact equality to the prior per-repository sums, not just pooled rates. `aggregate.json` retains full-precision per-repository bits in the order of `repos`, the three denominator arrays, applied-scale distributions and run checks; no token streams, weights, logits, or learned maps are retained.

## Local reproduction

```sh
python -IB /workspace/hydra-rescal-tokengate46/check.py --repos
# To retrain, choose a nonexistent output path:
python -IB /workspace/hydra-rescal-tokengate46/run.py /tmp/tokengate-replay.json
python -IB /workspace/hydra-rescal-tokengate46/check.py /tmp/tokengate-replay.json --repos
```

The source pins `/workspace/hydra-rescal-fitbudget46/{run.py,check.py,aggregate.json}` and inherits its transitive pins. Workers are isolated, bytecode disabled, CUDA hidden, single-threaded, and bounded at 720 seconds with a 10-second kill grace. The checker verifies controls, fit counts, selection hashes, exits, probes and summary consistency without loading a model. `--partial` accepts explicitly recorded missing seed results. This is **one nested calibration draw** on one shared panel, not independent repository replications across seeds or a throughput measurement.
