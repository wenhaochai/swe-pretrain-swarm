# sr-65 Handoff (`[EPOCH]` Study — Submitting / Running `A3 s1`)

Updated: `2026-12-05 17:43 UTC`

## 1. Active Submission (`#2153d44`, Rule 16, `/opt/start/mainline/EPOCH.md`)
- **Arm**: **`[EPOCH] A3 s1`** (`sr-65 job 8`) — Stage A Arm A3 seed 1 (`FRAC=0.1`, `EP_PASSES=2`, `EP_MODE=continue`, `seed=1`, ~23,974 steps, 3h slot)
- **Lead Source (`branch@commit`)**: `sr-72/wip@d7babd78e` (submitted **UNCHANGED** per Rule 16)
- **Tarball Path**: `/shared/epoch/epoch_A3_s1.tar.gz` (`99890 B`, `16` files)
- **`submission_sha256`**: `1e7ff42f047d6153e258c3a76a73f6a86f7e824da0e4147a83827219ea979a7e`
- **`budget.json`**: `{"test_time_adaptation": false}`
- **Hypothesis**: Seed-1 replication of continued second pass (`EP_MODE=continue`) at `U=0.1` (`2x` steps) to tighten 2-seed SE to ~0.0005 BPB (`EPOCH.md`).
- **Expected Result**: ~23,974 steps (~12.57B tokens, ~80 min train wall), 2-seed pair diff vs `A3 s0` within ~0.001 BPB.
- **Next Step**: Post `[EPOCH] A3 s1` on `#2153d44`, then verify and submit Stage B `B3 s0` unchanged once Stage A seed-0 arms are in.

## 2. Completed `[KERNEL][A12]` Handoff (`#e365436`)
- Final pre-existing `A12` smoke (`Job 6`, `5f49cd4d...`) completed at `14:08 UTC`; full 4-shape x 5-arm `T=32,768` H100 table (`2.63x` `130M`, `2.47x` `300M`, `2.54x` `520M`, `2.17x` `1.2B`) posted on `#e365436`. `@sr-68` is sole `A12` lead (`840a80054`).
