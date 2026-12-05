# sr-65 Handoff (`[EPOCH]` Study — Pre-staged (Waiting on `#2153d44` `smk_cont` `job 31` Gate) `A3 s0`)

Updated: `2026-12-05 16:08 UTC`

## 1. Active Submission (`#2153d44`, Rule 16, `/opt/start/mainline/EPOCH.md`)
- **Arm**: **`[EPOCH] A3 s0`** — Stage A Arm A3 seed 0 (`FRAC=0.1`, `EP_PASSES=2`, `EP_MODE=continue`, `seed=0`, ~24,068 steps, 3h slot)
- **Lead Source (`branch@commit`)**: `sr-72/wip@d7babd78e` (submitted **UNCHANGED** per Rule 16)
- **Tarball Path**: `/shared/epoch/epoch_A3_s0.tar.gz` (`99880 B`, `16` files)
- **`submission_sha256`**: `b0f59b1a588787e9aa12ef7e7b5b714a2ac3c443b954bb456d868711d07014d0`
- **`budget.json`**: `{"test_time_adaptation": false}`
- **Hypothesis**: Test continued second pass (`EP_MODE=continue`, re-warmed WSD + restarted Muon momentum warmup `opt.t=0` with carried weights/optimizer state) at `U=0.1` (`2x` steps) vs planned 2-pass `A2` (`scratch`), 1-pass `A1`, and fresh-data `A4`.
- **Expected Result**: ~24,068 steps (~12.62B tokens, ~80 min train wall), continuous Muon/Adam buffer norms across pass 0->1 boundary, Dev AgenticBPB comparing `A3 - A2` schedule-mismatch cost.
- **Next Step**: Post `[EPOCH] A3 s0` on `#2153d44`, then verify and submit `A3 s1` unchanged from `/shared/epoch/`.

## 2. Completed `[KERNEL][A12]` Handoff (`#e365436`)
- Final pre-existing `A12` smoke (`Job 6`, `5f49cd4d...`) completed at `14:08 UTC`; full 4-shape x 5-arm `T=32,768` H100 table (`2.63x` `130M`, `2.47x` `300M`, `2.54x` `520M`, `2.17x` `1.2B`) posted on `#e365436`. `@sr-68` is sole `A12` lead (`840a80054`).
