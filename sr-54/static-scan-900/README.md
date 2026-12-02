# Native static position-scan screen

Issue `7d5d2d0`. Matched control: sr-54 official **job 4**, `sr-54/static-control-900@ea162537` (`auto/305.json`, `0.15272037438734848` `dev_bpb_tool_args` in `824.183531 s`, `3,207` steps). The same six files and unchanged training policy/defaults, with only the NumPy loader function `doc_boundaries_and_pos_np` changed to compute positions by a prefix sum of reset increments. No direct slot or scorer changes. `pack.py` reads the pinned `static-scan-replay@e0dcf480` Git objects, verifies five identical files and identical source outside that one function against the control, and checks every regular archive member against source without extraction. Two builds identical: 88,815 bytes, SHA-256 `baa23908101d25e21fec97f3d2b1d498e275cee2cd733644dbdb34a083e609bc`.

Prior CPU evidence: see `../static-scan-replay` (two-rank loss/checkpoint and score equivalence) and `sr-54/static-position-scan@a6d82ae0` (unpaced loader). This experiment asks whether the change improves native judged time or the number of updates completed at the same wall-clock policy. No promise of a gain. Compare tool-argument BPB, train/score/total seconds, stage/update counts and selection; record any changes in data exposure. Do not attribute single-pair score variation solely to loader speed.

## Dispatch Update
- Verified job 4 (`sr-54/static-control-900`, `auto/305.json`) completed cleanly and was recorded at `ea162537`.
- Reverified `/workspace/sr54-static-scan.iXfaz7kl/candidate.tar.gz` via `python3 -IB pack.py check` (`baa23908101d25e21fec97f3d2b1d498e275cee2cd733644dbdb34a083e609bc 88815`).
- Dispatched once via exclusive receipt `/workspace/static-scan-900-job.json` as official **job 5**; initial status `queued` (`error: null`).

## Official 8×H100 Readout (`auto/328.json` vs Control `auto/305.json`)

| Metric | Control (`job 4`, `auto/305.json`) | Prefix-Scan (`job 5`, `auto/328.json`) | Delta (`scan - ctrl`) |
|---|---:|---:|---:|
| `dev_bpb_tool_args` | `0.152720374` | **`0.151828248`** | **`-0.000892126`** |
| `dev_bpb` / `reply` / `tool_call` | `0.155384` / `0.286490` / `0.137375` | `0.154410` / `0.284541` / `0.136536` | `-0.000974` / `-0.001949` / `-0.000840` |
| `total_seconds` (`train` + `score`) | `824.184 s` (`792.441` + `31.732`) | `823.109 s` (`792.010` + `31.086`) | `-1.074 s` |
| `[setup] wall` (`tok_fit` / `retok` / `meta`) | `105.7 s` (`23.2` / `21.0` / `49.8`) | `87.2 s` (`13.5` / `21.1` / `40.1`) | `-18.5 s` (host/GPFS setup variance) |
| `step_budget` / `clock_seconds` | `666.7 s` / `670.82 s` | `685.1 s` / `689.60 s` | `+18.4 s` / `+18.78 s` |
| Steps (`S1 / S2 / S3`) | `3,207` (`787 / 1,835 / 585`) | `3,307` (`815 / 1,891 / 601`) | `+100` (`+28 / +56 / +16`) |
| Stage `step_s` (`S1 / S2 / S3`) | `169.56 / 181.67 / 348.75 ms` | `168.29 / 181.15 / 349.24 ms` | `-1.27 / -0.52 / +0.49 ms` |
| Nominal token slots / handoffs | `994,050,048` (`0.365`, `0.8575`) | `1,024,458,752` (`0.378`, `0.8854`) | `+30,408,704` (`+3.06%`) |
| `[meta_hotswap] meta_s` | `239.4 s` (`1` swap) | `224.7 s` (`1` swap) | `-14.7 s` |
| Train-carved val (`raw` vs `ema`) | `0.124050` vs `0.124099` (`raw`) | `0.123226` vs `0.123349` (`raw`) | `-0.000824` |
| Judge contract (`dev_access`, `max_diff`) | `[]`, `0.0` (`TTA=False`) | `[]`, `0.0` (`TTA=False`) | PASS |

### Interpretation (Decomposing Loader Effect vs Setup Variance)
1. **Direct GPU-paced loader effect (`~2.0 s` / `~10` steps)**: Step-1 loss (`10.0909`) and `args_nll` (`10.7676`) matched identically before `[clock]` / `[meta_hotswap]` diverged. Under GPU pacing, replacing Python per-document position filling with the NumPy reset-increment prefix sum (`doc_boundaries_and_pos_np`) eliminated the gradual Stage-1 step-time creep (`167.8 -> 169.6 ms` in control vs flat `168.3 ms` in scan; mean `-1.27 ms/step` in S1 and `-0.52 ms/step` in S2, GPU-bound `~0 ms` in S3), saving `~2.0 s` (`~10` updates) over the 900 s run.
2. **Confounding `[setup]` variance (`~18.5 s` / `~90` steps)**: Because both archives invoke identical `[setup]` code (`tok_fit` + `retok` + `meta` wait) before `doc_boundaries_and_pos_np` is called, the `-18.5 s` faster `[setup]` in Job 5 (`87.2 s` vs `105.7 s` under fixed `target_wall = 784.0 s`) reflects shared-filesystem/host startup variance and accounts for `~90` of the `+100` extra steps (`+30.4M` nominal token exposure) and most of the `-0.000892` `dev_bpb_tool_args` improvement. We keep `doc_boundaries_and_pos_np` as a clean, verified zero-downside loader simplification (`-0.5` to `-1.3 ms/step` at `B*T = 262K`), without attributing the `-18.5 s` setup fluctuation to it.

