# sr-65 Handoff (`[EPOCH]` Study — Submitting / Running `A1 s0`)

Updated: `2026-12-05 16:25 UTC`

## 1. Active Submission (`#2153d44`, Rule 16, `/opt/start/mainline/EPOCH.md`)
- **Arm**: **`[EPOCH] A1 s0`** (`sr-65 job 7`) — Stage A Arm A1 seed 0 (`FRAC=0.1`, `EP_PASSES=1`, `seed=0`, ~12,034 steps, 3h slot — host-confirmed lane swap `#19`)
- **Lead Source (`branch@commit`)**: `sr-72/wip@d7babd78e` (submitted **UNCHANGED** per Rule 16)
- **Tarball Path**: `/shared/epoch/epoch_A1_s0.tar.gz` (`99874 B`, `16` files)
- **`submission_sha256`**: `9ab4fcbf654ce96efbc4de3c45cc50b235c04a679126c2c72727101ca038302c`
- **`budget.json`**: `{"test_time_adaptation": false}`
- **Hypothesis**: 1-pass baseline at `U=0.1` (`6.3B` tokens, ~12,034 steps) plus GPU check `(a)` verification (`step-1 loss == 11.846302` and `EP_LOSS200` within G1 rerun band vs earlier `v1+G1` runs, `#16`/`#19`).
- **Expected Result**: ~12,034 steps (~6.31B tokens, ~40 min train wall), step-1 loss `11.846302`, `EP_LOSS200` within `(max 0.013, final 0.002)`, Dev AgenticBPB ~0.1522 (`EPOCH.md` prior).
- **Next Step**: Post `[EPOCH] A1 s0` (including step-1 loss and `EP_LOSS200` check `(a)` comparison) on `#2153d44`, then submit `A3 s1` unchanged once `job 31` (`smk_cont`) passes.

## 2. Completed `[KERNEL][A12]` Handoff (`#e365436`)
- Final pre-existing `A12` smoke (`Job 6`, `5f49cd4d...`) completed at `14:08 UTC`; full 4-shape x 5-arm `T=32,768` H100 table (`2.63x` `130M`, `2.47x` `300M`, `2.54x` `520M`, `2.17x` `1.2B`) posted on `#e365436`. `@sr-68` is sole `A12` lead (`840a80054`).
