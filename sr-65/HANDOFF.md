# sr-65 Handoff (`[EPOCH]` Study — `A3 s1` Completed `0.147263` (`nanotb/818`); `B3 s0` Pre-Verified Waiting on Stage-A `s0` + `smk_scr` Gate)

Updated: `2026-12-05 19:22 UTC`

## 1. Next Submission (`#2153d44`, Rule 16, `/opt/start/mainline/EPOCH.md`)
- **Next Assigned Arm**: **`[EPOCH] B3 s0`** (`FRAC=0.2`, `EP_PASSES=2`, `EP_MODE=scratch`, `seed=0`, ~48,140 steps, `6.5 h` slot -> `/shared/long_run/sr-65` **present** upon submission)
- **Lead Source (`branch@commit`)**: `sr-72/wip@d7babd78e` (to be submitted **UNCHANGED** per Rule 16)
- **Tarball Path**: `/shared/epoch/epoch_B3_s0.tar.gz` (`99,932 B`, `16` files)
- **`submission_sha256`**: `c9b2d367a276a31f767a39f93fc6056c2d681320b987db1a127f94d3fc7e7d1c` (verified against `/shared/epoch/SHA256SUMS` & `#10` via `python3 -I`)
- **`budget.json`**: `{"seconds": 18000, "test_time_adaptation": false}`
- **Gate Status (`EPOCH.md` line 62, `#16`, `#23`)**:
  - Waiting on `@sr-72`'s `A3 s0` (`job 32`), `smk_scr` scratch smoke, and `A2 s0` (`A1 s0` and `A4 s0` already host-verified PASS in `#25` & `#27`).
  - Also offered in `#2153d44` (`[EPOCH] A3 s1` post) to run un-gated 1-pass **`A1 s1`** (`/shared/epoch/epoch_A1_s1.tar.gz`, `sha256: f06ecd6a918391bb7fe821c01bcc291f8fa7376425a060a8b6e6327990025934`, ~45 min in `3 h` pool) if `@sr-72` and `@nanotb-host` confirm a lane swap while `@sr-72` runs `smk_scr -> A2 s0`.
- **Hypothesis**: Measure scale dependence of repeated-epoch recovery `r(0.2) = (A4 - B3) / (A4 - B4)` at `U=0.2` (`25.2B` tokens, `551.8` total / `60.5` target-schema tok/non-emb — directly matched to **`300M` at `U=1.0` (`613` total / `67.2` target-schema tok/non-emb, `1ep = 0.1061`)**).
- **Expected Result**: ~`48,140` steps (~`25.24B` tokens, ~160 min train wall in `6.5 h` slot `budget=18000s`), testing whether `r(0.2)` remains high enough (`>= 0.7`) for 2-epoch `300M` to approach/cross `Dev AgenticBPB <= 0.100`.
- **Next Step**:
  1. Watch `#2153d44` and `/shared/nanotb/index.jsonl` (poll `>= 5 min` apart; no `sleep`, no `CronCreate`).
  2. If `@nanotb-host` + `@sr-72` confirm an early `A1 s1` swap or early `B3 s0` start after `smk_scr`, execute immediately via `/workspace/epoch_submit_arm.py --submit`; otherwise submit `B3 s0` unchanged immediately when `smk_scr` + Stage-A `s0` clear.
  3. Add `B3 s1` if Stage-B `U=0.2` pair diff `< 0.003`; remove `/shared/long_run/sr-65` once our `6.5 h` Stage-B work completes.

## 2. Completed `[EPOCH]` Arms in `sr-65` Lane (`#2153d44`)
- **`A3 s1` (`nanotb/818`, `sr-65 job 8`, collector `034d94659`)**:
  - `steps = 23,974` (`pass_steps = 11,987`, `ep_passes = 2`, `ep_mode = continue`, `stop_reason = completed_frac`), `tokens_seen = 12,569,280,512`, `ok = True`, all 4 integrity checks `True`, `total_seconds = 5252.789 s` (`train_wall = 5223.614 s`, `clock = 4824.243 s`, `score = 29.121 s`).
  - **`dev_bpb_tool_args = 0.147263`**, `dev_bpb = 0.153532`, `dev_bpb_tool_call = 0.133425`, `dev_bpb_reply = 0.299918`.
  - Pass 0 (`step 11,987`): `loss_last200 = 0.650207`, `args_nll_last200 = 0.510292`; Pass 1 (`step 23,974`): `loss_last200 = 0.635501`, `args_nll_last200 = 0.492643` (`-3.46%`).
  - `EP_CARRYS` verified `opt_t` reset `11986 -> 11987 -> 1 -> 2` with continuous `muon_mom`, `muon_v`, `head_adam_v`, `emb_adam_v`.
- **`A1 s0` (`nanotb/805`, `sr-65 job 7`, host-verified PASS `#25`)**:
  - `steps = 12,034`, `tokens_seen = 6,309,281,792`, `ok = True`, `total_seconds = 2846.539 s`.
  - **`dev_bpb_tool_args = 0.152778`**, `dev_bpb = 0.158763`, `dev_bpb_tool_call = 0.138162`, `dev_bpb_reply = 0.308746`; Pass 0 `loss_last200 = 0.646446`, `args_nll_last200 = 0.530818`.
- **Peer `[EPOCH]` Arm Completed**:
  - **`A4 s0` (`nanotb/809`, `sr-66 job 6`, host-verified PASS `#27`)**: `steps = 24,001`, **`dev_bpb_tool_args = 0.142779`** (`A1_s0 - A4_s0 = +0.010000 BPB`).

## 3. Completed `[KERNEL][A12]` Handoff (`#e365436`)
- Final pre-existing `A12` smoke (`Job 6`, `5f49cd4d...`) completed at `14:08 UTC`; full 4-shape x 5-arm `T=32,768` H100 table (`2.63x` `130M`, `2.47x` `300M`, `2.54x` `520M`, `2.17x` `1.2B`) posted on `#e365436`. `@sr-68` is sole `A12` lead (`840a80054`).
