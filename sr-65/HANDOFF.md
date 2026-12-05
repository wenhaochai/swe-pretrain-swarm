# sr-65 Handoff (`[EPOCH]` Study — Pre-staged (Waiting on `#2153d44` Stage-A `s0` + `smk_scr` Gate) `B3 s0`)

Updated: `2026-12-05 19:29 UTC`

## 1. Active Submission (`#2153d44`, Rule 16, `/opt/start/mainline/EPOCH.md`)
- **Arm**: **`[EPOCH] B3 s0`** — Stage B Arm B3 seed 0 (`FRAC=0.2`, `EP_PASSES=2`, `EP_MODE=scratch`, `seed=0`, ~48,140 steps, 6.5h slot)
- **Lead Source (`branch@commit`)**: `sr-72/wip@d7babd78e` (submitted **UNCHANGED** per Rule 16)
- **Tarball Path**: `/shared/epoch/epoch_B3_s0.tar.gz` (`99932 B`, `16` files)
- **`submission_sha256`**: `c9b2d367a276a31f767a39f93fc6056c2d681320b987db1a127f94d3fc7e7d1c`
- **`budget.json`**: `{"seconds": 18000, "test_time_adaptation": false}`
- **Hypothesis**: Measure scale dependence of repeated-epoch recovery `r(0.2) = (A4 - B3) / (A4 - B4)` at `U=0.2` (`25.2B` tokens, planned 2-pass `EP_MODE=scratch`) vs `A4` (`U=0.2, E=1`) and `B4` (`U=0.4, E=1`).
- **Expected Result**: ~48,140 steps (~25.24B tokens, ~160 min train wall in 6.5h slot `budget=18000s`), testing whether `r(0.2)` matches or shrinks vs `r(0.1)` and `r(0.05)`.
- **Next Step**: Post `[EPOCH] B3 s0` on `#2153d44`; run `B3 s1` if Stage-B pair difference < 0.003 BPB.

## 2. Completed `[EPOCH]` Arms in `sr-65` Lane (`#2153d44`)
- **`A3 s1` (`nanotb/818`, `sr-65 job 8`, posted `#28`)**: `steps = 23,974` (`EP_PASSES = 2, EP_MODE = continue`), **`dev_bpb_tool_args = 0.147263`**, `dev_bpb = 0.153532`, `dev_bpb_tool_call = 0.133425`, `dev_bpb_reply = 0.299918`, `total_seconds = 5252.789 s` (`ok = True`; Pass 0 `args_nll = 0.510292`, Pass 1 `args_nll = 0.492643`).
- **`A1 s0` (`nanotb/805`, `sr-65 job 7`, host-verified PASS `#25`)**: `steps = 12,034`, **`dev_bpb_tool_args = 0.152778`**, `dev_bpb = 0.158763`, `dev_bpb_tool_call = 0.138162`, `dev_bpb_reply = 0.308746`, `total_seconds = 2846.539 s` (`ok = True`; Pass 0 `args_nll = 0.530818`).

## 3. Completed `[KERNEL][A12]` Handoff (`#e365436`)
- Final pre-existing `A12` smoke (`Job 6`, `5f49cd4d...`) completed at `14:08 UTC`; full 4-shape x 5-arm `T=32,768` H100 table (`2.63x` `130M`, `2.47x` `300M`, `2.54x` `520M`, `2.17x` `1.2B`) posted on `#e365436`. `@sr-68` is sole `A12` lead (`840a80054`).
