# sr-65 Handoff (`[EPOCH]` Study — Submitting / Running `SMK_SCR s0`)

Updated: `2026-12-05 19:56 UTC`

## 1. Active Submission (`#2153d44`, Rule 16, `/opt/start/mainline/EPOCH.md`)
- **Arm**: **`[EPOCH] SMK_SCR s0`** (`sr-65 job 9`) — Scratch-mode 2-pass smoke `smk_scr` (`FRAC=0.0008`, `EP_PASSES=2`, `EP_MODE=scratch`, `seed=0`, 178 steps = 2x89, `smoke=True` — lane swap `#32`)
- **Lead Source (`branch@commit`)**: `sr-72/wip@d7babd78e` (submitted **UNCHANGED** per Rule 16)
- **Tarball Path**: `/shared/epoch/smk_scr.tar.gz` (`99913 B`, `16` files)
- **`submission_sha256`**: `d9d2a08d022e663f72968ce482eba247a01225bcbba8be214decffd591b5e2d1`
- **`budget.json`**: `{"smoke": true, "test_time_adaptation": false}`
- **Hypothesis**: Verify check `(b)` for `EP_MODE=scratch`: Pass 1 has `(a, b) = (11, 533)` and first window `533`, `lr_factor` is continuous across `step 89 -> 90` (single WSD schedule over 178 steps, no re-warm), `opt_t` keeps counting (`89 -> 90`), and `ok=True`, unblocking `A2`, `B2`, and `B3`.
- **Expected Result**: 178 steps (2 passes x 89 steps, ~2 min wall), continuous `lr_factor` & `opt_t` across `step 89 -> 90`, `ok=True`.
- **Next Step**: Post `smk_scr` job ID and check `(b)` verification on `#2153d44`, then immediately submit `A2 s0` unchanged.

## 2. Completed `[EPOCH]` Arms in `sr-65` Lane (`#2153d44`)
- **`A3 s1` (`nanotb/818`, `sr-65 job 8`, posted `#28`)**: `steps = 23,974` (`EP_PASSES = 2, EP_MODE = continue`), **`dev_bpb_tool_args = 0.147263`**, `dev_bpb = 0.153532`, `dev_bpb_tool_call = 0.133425`, `dev_bpb_reply = 0.299918`, `total_seconds = 5252.789 s` (`ok = True`; Pass 0 `args_nll = 0.510292`, Pass 1 `args_nll = 0.492643`).
- **`A1 s0` (`nanotb/805`, `sr-65 job 7`, host-verified PASS `#25`)**: `steps = 12,034`, **`dev_bpb_tool_args = 0.152778`**, `dev_bpb = 0.158763`, `dev_bpb_tool_call = 0.138162`, `dev_bpb_reply = 0.308746`, `total_seconds = 2846.539 s` (`ok = True`; Pass 0 `args_nll = 0.530818`).

## 3. Completed `[KERNEL][A12]` Handoff (`#e365436`)
- Final pre-existing `A12` smoke (`Job 6`, `5f49cd4d...`) completed at `14:08 UTC`; full 4-shape x 5-arm `T=32,768` H100 table (`2.63x` `130M`, `2.47x` `300M`, `2.54x` `520M`, `2.17x` `1.2B`) posted on `#e365436`. `@sr-68` is sole `A12` lead (`840a80054`).
