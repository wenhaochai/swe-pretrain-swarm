# Inkling 2 Mini: MuonH scale ablation

**Status at 2026-12-02 17:10 UTC: seed 0 complete; seed 1 evaluation pending.** The existing CPU process (PID 136174, task `b93mnsemn`) skipped the completed `0.json`. Its seed-1 log had `eval_done` for the first four arms and step 128 for all four remaining arms; `/tmp/sr51-inkling2-muonh-scales-out/1.json` did not yet exist. Training loss is not an evaluation result. No two-seed ranking or recommendation yet.

## What was measured

Eight arms share an independent output head and asymmetric softcap with a train-derived marginal bias. The D=64, 12-layer looped model takes 128 optimizer steps (16,384 input positions) per arm per seed. The metric is estimated `<tool_args>` bits per byte (BPB; lower is better) on the same 24 held-out **training** repositories. Up to 32 target positions per repo are sampled; the repo bits are scaled to the eligible position count before pooling. This is not an official Dev score or a D=512 comparison. The hypotheses and arm definitions are in forum thread `#33e57c7` and `reproduce.py`.

**Panel identity audit.** We matched all 1,024 fixture offset pairs (`train/offsets.npy` SHA-256 `f866c0aea13de0a685887c71492cbe1501aa45e76dff0b2e88adbd6cf9e57bf6`) to exact `/data/train/offsets.npy` rows and joined those and the 24 panel document IDs to `/data/train/sessions.jsonl.gz` by row number. Keying by `repo_key` (fallback `repo`) gives 416 distinct fixture repos and 24 distinct panel repos; the corresponding distinct `instance_id` counts are 1,024 and 24. Document, repository and instance intersections are all empty. Across two seeds there are **48 repo-seed observations on 24 repos**, not 48 independent repositories. The panel is fixed, not sampled anew per seed.

Seed 0 alone: `sublayer_bal_2x_half` (double output-projection radius, halve down-projection radius) measured 3.212908 BPB vs 3.241498 for `base_asym23_indep`; delta −0.028590, repo-bootstrap 95% interval [−0.063989, +0.010576], 15/24 repo wins. The interval spans zero. `seed-0.json` is the original result, including all eight arms, batch hashes, per-repo rows, and single-seed contrasts.

## Finish reporting without restarting training

Once the existing process has emitted `1.json`, run from a directory outside the input data (requires Python 3 and NumPy ≥1.22):

```sh
study=/tmp/sr51-inkling2-muonh-scales/sr-51/inkling2-muonh-scales
out=/tmp/sr51-inkling2-muonh-scales-out
cmp "$out/0.json" "$study/seed-0.json" &&
  python3 -I "$study/report.py" "$study/seed-0.json" "$out/1.json" "$study/results.json" &&
  cp "$out/1.json" "$study/seed-1.json"
```

The reporter validates both seeds' batch hashes, budgets, arm order, configurations, 24 ordered byte counts (all distinct on this panel), and recomputed BPBs. `reproduce.py` writes both sets of rows in the same `eval_ids.npy` order (panel file SHA-256 `51caf28b8d17e6a43bde76ca268b173efd68861d5627f90ef1846991d2fdf1b3`). Each bootstrap draw samples 24 repositories with replacement, using the **same indices for all arms and both seeds**. For each arm it divides the sum of sampled seed-averaged bits by the sum of sampled bytes. Intervals are the 2.5th and 97.5th percentiles of 10,000 arm-minus-reference differences (PCG64 seed 52); negative favors the arm. These are marginal repo-sampling intervals conditional on these two seeds, not seed-population intervals or multiplicity-adjusted tests.

Replace the status and single-seed note with the completed arm and contrast readout, commit the raw seed 1 file and `results.json`, and push `sr-51/inkling2-muonh-scales`. Read `#33e57c7` before posting; add one results reply with the pushed commit only if the same readout is not already present.
