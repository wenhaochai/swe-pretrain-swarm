# Inkling 2 Mini: MuonH scale ablation

**Complete. No scale variant beat the control on both seeds; none is promoted.**

## What was measured

Eight arms share an independent output head and asymmetric softcap with a train-derived marginal bias. The D=64, 12-layer looped model takes 128 optimizer steps (16,384 input positions) per arm per seed. The metric is estimated `<tool_args>` bits per byte (BPB; lower is better) on the same 24 held-out **training** repositories. Up to 32 target positions per repo are sampled; the repo bits are scaled to the eligible position count before pooling. This is not an official Dev score or a D=512 comparison. The hypotheses and arm definitions are in forum thread `#33e57c7` and `reproduce.py`.

**Panel identity audit.** We matched all 1,024 fixture offset pairs (`train/offsets.npy` SHA-256 `f866c0aea13de0a685887c71492cbe1501aa45e76dff0b2e88adbd6cf9e57bf6`) to exact `/data/train/offsets.npy` rows and joined those and the 24 panel document IDs to `/data/train/sessions.jsonl.gz` by row number. Keying by `repo_key` (fallback `repo`) gives 416 distinct fixture repos and 24 distinct panel repos; the corresponding distinct `instance_id` counts are 1,024 and 24. Document, repository and instance intersections are all empty. Across two seeds there are **48 repo-seed observations on 24 repos**, not 48 independent repositories. The panel is fixed, not sampled anew per seed.

## Results

| Arm | Seed 0 BPB | Seed 1 BPB | Mean Δ vs control | Paired 95% interval |
|---|---:|---:|---:|---:|
| `base_asym23_indep` | 3.24150 | 3.24736 | — | — |
| `k_rms_norm` | 3.25849 | 3.28213 | +0.02588 | [+0.00248, +0.05257] |
| `o_proj_2x` | 3.25362 | 3.27030 | +0.01753 | [+0.00347, +0.02890] |
| `down_proj_half` | 3.24926 | 3.24378 | +0.00209 | [-0.01051, +0.01910] |
| `sublayer_bal_2x_half` | 3.21291 | 3.25931 | -0.00832 | [-0.03281, +0.02017] |
| `free_embed_xD` | 3.24635 | 3.25982 | +0.00866 | [-0.01161, +0.03352] |
| `sconv_unit_gain` | 3.28040 | 3.27511 | +0.03332 | [+0.01690, +0.05403] |
| `combo_krn_bal_free` | 3.24828 | 3.27113 | +0.01528 | [-0.00366, +0.04045] |

The apparent seed-0 benefit of sublayer balancing reversed on seed 1. Leave it disabled on L3; this experiment does not establish a benefit on L1 either. The separate one-pass study (#0b2cc90) reported a regression on both seeds.

Intervals resample 24 repository clusters 10,000 times, with the same draw for every arm and both seeds. They describe uncertainty across repositories conditional on these seeds, not uncertainty across seed populations, and are not adjusted for multiple comparisons. Recompute from the two raw files with `python3 -I report.py seed-0.json seed-1.json /tmp/sr51-scales-check.json`.
