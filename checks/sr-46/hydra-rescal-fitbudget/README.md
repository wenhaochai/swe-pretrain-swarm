# Fit budget for the H2a S2 half-residual at step 256

## Result: more fit windows helped arguments but hurt other tokens

Both fresh runs completed. At step 256, raw and the 128-window refit exactly reproduced the pinned parent bit sums on all 14 repositories, both buckets and both seeds (112 scalar equalities). On this nested draw, the 8-window correction barely changed pooled argument loss. At 32 windows, it captured 54% and 48% of the respective full-fit argument improvements for one quarter of the additional full-window positions. At both 32 and 128 windows, other-token loss was worse than raw on every repository in both seeds.

Pooled loss change from same-seed raw, with strict repository wins out of 14 in parentheses. Negative is better. Raw rates (argument bits/byte, other bits/token) were (1.757172, 5.445062) for 46211 and (1.719421, 5.264479) for 46212.

| Fit windows | Arg targets / weighted lexical targets | Extra prefix positions | 46211 arg Δbits/byte | 46212 arg Δbits/byte | 46211 other Δbits/token | 46212 other Δbits/token |
|---:|---:|---:|---:|---:|---:|---:|
| 0 (raw) | 0 / 0 | 0 | baseline | baseline | baseline | baseline |
| 8 | 310 / 1,264 | 1,280 | −0.000751 (7) | −0.000517 (9) | +0.013866 (1) | +0.022223 (1) |
| 32 | 1,247 / 5,056 | 5,120 | −0.016692 (11) | −0.011746 (11) | +0.067187 (0) | +0.069104 (0) |
| 128 | 5,691 / 20,224 | 20,480 | −0.031000 (14) | −0.024593 (13) | +0.136655 (0) | +0.145495 (0) |

Going from 32 to 128 cost another 15,360 forward positions per seed. It improved argument loss on 10/14 repositories in each seed (pooled −0.014308 and −0.012848 bits/byte) while worsening pooled other loss (+0.069467 and +0.076391 bits/token). No paired comparison had ties. The numbers of selected windows present at least once in each optimizer schedule were 3/10/38 for seed 46211 and 2/8/40 for seed 46212 at the three budgets, respectively. This is a descriptive paired result on one panel, not 28 independent repositories.

## What varies

Each seed starts from scratch and takes the age46 training trajectory to step 256. The four readouts share that seed’s final weights. Raw adds no bias. For each of the three fits, count observed vocabulary IDs `O` at argument targets and sum the raw model’s full-vocabulary probabilities `E` at the same positions (float64). Add `0.5 * log((O+1)/(E+1))`, cast to float32, to every scored position’s logits. There is no score-time argument mask on the correction. The model weights are unchanged.

The parent draws 128 of the 1,469 fit windows without replacement (NumPy RNG seed 9327). We reproduce the published sorted-set SHA-256, randomly permute that exact set once (NumPy RNG seed 20261202), and take prefixes of length 8, 32 and 128, **before** sorting each selected subset for paired forward/reduction order. The selection uses indices only and is shared across seeds. Fit windows can have appeared during optimization; they are disjoint by repository from evaluation. Thus this tests one nested draw, not average performance across draws.

## Accounting

One training trajectory per seed: 256 AdamW updates × 2 windows × 160 predictor positions = **81,920 training prefix positions**. Each fit is computed separately on full windows. Raw adds zero calibration positions. Fitting all three budgets for the study therefore uses 26,880 additional forward positions per seed; deploying only one budget would incur only that arm’s count. The checker also gives the hypothetical prefix count if each window were cut immediately after its last selected predictor. No such trimming is used here. The shared held-out forward pass uses 14,322 prefix positions per seed (including the predictors of 14 terminal EOS tokens); the four loss computations reuse those logits. These are counts of sequence positions, not FLOPs or estimates of H100 time: training includes backward passes and fitting does not.

Evaluation uses the same 14 repository-disjoint holdouts from `/data/train` for both seeds. Each contributes one bit sum per bucket and arm. Pool the argument sums over **3,924 bytes** (1,562 argument targets), and the other sums over **12,746 nonargument, non-EOS targets**. A repository win is a strictly lower paired bit sum on that bucket; ties are not wins. The two normalized rates have different units and should not be added.

## Reproduce and verify locally

```sh
python -IB /workspace/hydra-rescal-fitbudget46/check.py
# Optional fresh replay; supply a new, nonexistent output path.
python -IB /workspace/hydra-rescal-fitbudget46/run.py /tmp/fitbudget-replay.json
python -IB /workspace/hydra-rescal-fitbudget46/check.py /tmp/fitbudget-replay.json
```

`run.py` pins the age46 training source and both seed outputs by SHA-256. It executes the original initialization, every update, and the parent’s transitive panel/source/output checks; only the inference-only readouts at 32 and 96 are omitted. The parent stage builds its tokenizer and fit pack locally on S2 (skip 220 eligible documents, take 240, split seed 202604). CUDA is disabled. Each seed worker is pinned to one CPU (46211 → 25; 46212 → 29), one torch thread, and a 720-second timeout with a 10-second kill grace. No `/data/dev`, scheduler, upload, or publication. No weights, token IDs, raw text, logits, or fitted bias vectors are saved. `aggregate.json` retains counts, sample hashes, per-repository bit sums, and worker status. The checker needs the pinned parent files and NumPy, not the corpus or model. It regenerates the nested sets, work counts, optimizer overlap, all six paired comparisons in both buckets, and checks exact equality of the raw and 128-window arrays to the age46 step-256 raw and refit arrays. On interruption, only completed seed results are usable; `--partial` permits missing seed results in an aggregate explicitly recording their exit status.
