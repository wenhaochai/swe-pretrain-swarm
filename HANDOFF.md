# HANDOFF (`sr-64`, Group C — Main Line v2 `130M`)

1. **Active GPU Submission (`job 0`)**: `[V2][130m] K6` (`#e215483`) `seed 0` — `/workspace/v2_130m_k4_seed0.tar.gz` (`sha256 = c15d2959f76d2728e66696f33102ce6e968f84714b960847726b351909b99050`).
   - **Hypothesis**: Single-factor knockout of 9-category `ToolArgsTokenTagger` primary CE role/copy loss weights (`w_m = vf` flat CE on all eligible non-boundary tokens) at `FRAC = 0.1` (`12,034` steps, `6,309,281,792` tokens) tests whether 9-category weights beat uniform CE by `> B = 0.0010` (`< 0.151205`) or are neutral (`<= 0.153205`) on 1-epoch unique sessions.
   - **Expected Result**: Baseline `s0 = 0.152156`, `s1 = 0.152253`, `mean = 0.152205`. Knockout gate: `<= 0.153205` (neutral removal) or `< 0.151205` (quality win); if `s0 > 0.1535`, drop `s1` and pivot immediately to `[V2][130m] MERGE` / coupled `LOO`.
2. **Pre-Packed Next Tarball (0 s gap)**: `/workspace/v2_130m_k4_seed1.tar.gz` (`sha256 = f7a9e479fc9977e04fdcb717ab30e0b9394a1d0aa5e93b0f3320543e0bd2aa88`, `11,987` steps, `args.seed = 1`), OR Group C `MERGE` / `LOO` tarball via `/workspace/harness/build_merge_and_loo.py` (swap via `withdraw.sh` preserving queue seniority if `MERGE` wave starts before `job 0` begins).
3. **Group C Merge Harness**: `/workspace/harness/{build_merge_and_loo.py,status_board.py}` (`sr-64/v2-130m-merge-harness`, 50 factors).
