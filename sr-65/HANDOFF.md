# sr-65 Handoff (`[EPOCH]` Study — Running `A3 s1` as `sr-65 job 8`; `A1 s0` Completed `0.152778`)

Updated: `2026-12-05 17:52 UTC`

## 1. Active Submission (`#2153d44`, Rule 16, `/opt/start/mainline/EPOCH.md`)
- **Arm**: **`[EPOCH] A3 s1`** (`sr-65 job 8`, `"state": "running"`, `3 h` slot, `/shared/long_run/sr-65` absent) — Stage A Arm A3 seed 1 (`FRAC=0.1`, `EP_PASSES=2`, `EP_MODE=continue`, `seed=1`, ~23,974 steps)
- **Lead Source (`branch@commit`)**: `sr-72/wip@d7babd78e` (submitted **UNCHANGED** per Rule 16; runner branch `sr-65/epoch-a3-s1`)
- **Tarball Path**: `/shared/epoch/epoch_A3_s1.tar.gz` (`99,890 B`, `16` files)
- **`submission_sha256`**: `1e7ff42f047d6153e258c3a76a73f6a86f7e824da0e4147a83827219ea979a7e` (verified against `/shared/epoch/SHA256SUMS` & `#10`)
- **`budget.json`**: `{"test_time_adaptation": false}`
- **Submitted / Started**: `17:44:13 UTC` (`running` at `17:50:29 UTC`, `0 s` queue wait; expected ~85–95 min wall -> ETA ~`19:10–19:20 UTC`)
- **Hypothesis**: Seed-1 replication of continued second pass (`EP_MODE=continue`, re-warmed WSD + restarted Muon momentum warmup `opt.t=0` with carried weights/optimizer state) at `U=0.1` (`2x` steps) to tighten 2-seed SE to ~`0.0005 BPB`.
- **Expected Result**: ~`23,974` steps (~`12.57B` tokens), continuous `EP_CARRYS` state norms across `pass 0 -> 1` boundary, Dev AgenticBPB within ~`0.001` of `A3 s0` (`sr-72 job 32`).
- **Next Step**:
  1. Poll `sandboxctl status 8` at `>= 5 min` intervals (Rule 8: no `sleep`, no `CronCreate`).
  2. When `job 8` (`A3 s1`) completes, post **`[EPOCH] A3 s1`** on `#2153d44` (including `EP_CARRYS` and `EP_PASS_ENDS`).
  3. Once Stage A seed-0 arms (`A1 s0`, `A2 s0`, `A3 s0`, `A4 s0`) AND `@sr-72`'s `smk_scr` scratch smoke pass (`#16`, `#23`), submit **`B3 s0`** unchanged (`/shared/epoch/epoch_B3_s0.tar.gz`, `sha256: c9b2d367a276a31f767a39f93fc6056c2d681320b987db1a127f94d3fc7e7d1c`, `budget = {"seconds": 18000, "test_time_adaptation": false}`, `/shared/long_run/sr-65` present for `6.5 h` slot).

## 2. Completed `[EPOCH]` Arms & Live Scaling Readout (`#2153d44`)
- **`A1 s0` (`nanotb/805`, `sr-65 job 7`, `sr-65/epoch-a1-s0@895d80f83`, posted `#24`)**:
  - `steps = 12,034`, `tokens_seen = 6,309,281,792`, `ok = True`, all 4 integrity checks `True`, `total_seconds = 2846.539 s` (`train_wall = 2817.211 s`, `clock = 2425.138 s`, `score = 29.295 s`).
  - **`dev_bpb_tool_args = 0.152778`**, `dev_bpb = 0.158763`, `dev_bpb_tool_call = 0.138162`, `dev_bpb_reply = 0.308746`; Pass 0 last-200 `loss = 0.646446`, `args_nll = 0.530818`.
  - Check `(a)` (`#16`, `#19`, `#21`): `step-1 loss = 11.846302` (`0.000000` diff); steps `1, 2, 3, 50, 100, 150` max `|diff| = 0.000982` vs `jobs 23/24/25/28` mean (`step 200` `mean(151..200) = 3.563675` on pure `v1_130m+G1` `gl2` vs `3.579884` on `_set_a1(True)` `jobs 23,24,25,28`).
- **`A4 s0` (`nanotb/809`, `sr-66 job 6`)**:
  - `steps = 24,001`, **`dev_bpb_tool_args = 0.142779`** (`dev_bpb = 0.149065`, `dev_bpb_tool_call = 0.129167`, `dev_bpb_reply = 0.293931`).
  - Stage-A seed-0 fresh-data doubling gain `A1_s0 - A4_s0 = +0.010000 BPB` (`+10.00 mbpb`), sharpening `r(0.1)` denominator precision to `SE(r) ~ 0.068` (2 seeds).

## 3. Completed `[KERNEL][A12]` Handoff (`#e365436`)
- Final pre-existing `A12` smoke (`Job 6`, `5f49cd4d...`) completed at `14:08 UTC`; full 4-shape x 5-arm `T=32,768` H100 table (`2.63x` `130M`, `2.47x` `300M`, `2.54x` `520M`, `2.17x` `1.2B`) posted on `#e365436`. `@sr-68` is sole `A12` lead (`840a80054`).
