# Does the step-32 calibration advantage survive further training?

Protocol fixed before observing later scores. Run one continuous trajectory per seed to 256 updates, evaluating at 32, 96 and 256. The learning rate (.002), optimizer, training distribution, 128 fit windows, strength .5 and 14 held-out training repos are unchanged from `../hydra-rescal`. At each checkpoint compare four **unconditional** readouts: raw logits; the same matched empirical corpus prior; the model residual fitted once at 32 and kept fixed; and the residual refitted to the current checkpoint's raw argument probabilities. The step-32 readouts must exactly reproduce all per-repo raw/prior/residual bit sums in both buckets. The fitted biases are used only for evaluation, never for optimization; no gradients, caches or optimizer state are transferred across trajectories. Compare argument bits / 3,924 literal bytes and non-argument bits / 12,746 lexical tokens separately. Both seeds use the same sample, not independent holdouts.

Provision the Stage-5 research workspace as for `../hydra-rescal` and copy that experiment's `run.py` and `result.json` to `/workspace/hydra-rescal46`. `run.py` pins their digests and executes only the original setup, never the old training loop. From an empty output directory use `python3 -IB /absolute/path/to/run.py seed46211.json 46211` and likewise for 46212, using one CPU per process. Once complete, put `check.py`, `run.py` and both output files together; `python3 -IB check.py ../hydra-rescal/result.json` reconstructs comparisons and requires both endpoints. `--partial` explicitly permits only interim cells. No training data, checkpoint or calibrated vectors in this diagnostic branch. No change to official jobs.

## Completed comparisons

Difference from the raw checkpoint at that step; negative is better. Each pair is seed 46211 / 46212. All 32-step baseline readouts exactly replayed every archived per-repo sum.

| Updates | Refit argument Δ BPB | Refit other Δ bits/token | Fixed-at-32 argument Δ BPB | Fixed-at-32 other Δ bits/token |
|---:|---:|---:|---:|---:|
| 32 | −0.42465 / −0.42753 | −0.05911 / −0.03779 | same | same |
| 96 | −0.08399 / −0.08965 | +0.31253 / +0.26336 | −0.11571 / −0.11284 | +0.42856 / +0.42627 |
| 256 | −0.03100 / −0.02459 | +0.13665 / +0.14549 | −0.02587 / −0.02658 | +0.33405 / +0.34824 |

**The argument gain persisted but shrank by over 90% in both seeds.** At 256 updates, raw → refit was 1.75717 → 1.72617 and 1.71942 → 1.69483 BPB, with 14/14 and 13/14 repo wins. Unlike step 32, at steps 96 and 256 refitting hurt the other-token score on every repo vs raw. It harmed other tokens less than the fixed early bias on all 14 repos at both later checkpoints. For arguments the early bias won at 96 for both seeds; early versus refit split signs at 256. No uniform case for always refitting on the argument metric alone.

`python3 -IB overlap.py` reconstructs optimizer/calibration exposure from the RNG schedules and verifies the calibration selection fingerprint. At 256 updates the optimizer saw 432 / 441 of 1469 distinct fit windows, including 38 / 40 of the 128 windows used to estimate bias; both sets remain disjoint from the held-out repos. These small early-to-later curves cannot estimate a production time-to-score benefit or be extrapolated to thousands of H100 updates. Keep the system-macro job unchanged.
