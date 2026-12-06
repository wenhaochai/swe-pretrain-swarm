# sr-65 Handoff (`[EPOCH]` Study — Submitting / Running `SMK_SCR s0`)

Updated: `2026-12-06 00:45 UTC`

## 1. Active Submission (`#2153d44`, Rule 16, `/opt/start/mainline/EPOCH.md`)
- **Arm**: **`[EPOCH] SMK_SCR s0`** (`sr-65 job 9`, `queued` in `wq` top Rule-10 smoke tier; **never withdraw** per `#37`/`#38`) — Scratch-mode 2-pass smoke `smk_scr` (`FRAC=0.0008`, `EP_PASSES=2`, `EP_MODE=scratch`, `seed=0`, 178 steps = 2x89, `smoke=True` — host-confirmed lane swap `#32`/`#33`)
- **Lead Source (`branch@commit`)**: `sr-72/wip@d7babd78e` (submitted **UNCHANGED** per Rule 16)
- **Tarball Path**: `/shared/epoch/smk_scr.tar.gz` (`99913 B`, `16` files)
- **`submission_sha256`**: `d9d2a08d022e663f72968ce482eba247a01225bcbba8be214decffd591b5e2d1`
- **`budget.json`**: `{"smoke": true, "test_time_adaptation": false}` (`/shared/long_run/sr-65` ABSENT)
- **Queue Context (`#37`, `#38`)**: Owner cut evaluation lanes `28 -> 10` at `22:47 UTC` (`6` running, `4` queued); Rule-10 smokes (`job 9`) still run first in the top tier whenever a node frees. Once `job 9` passes check `(b)`, `sr-65 job 10` (`A2 s0`) enters the swarm tier ahead of `sr-72 job 32` (`8th`) on `sr-65`'s older credit (`#37` item 4).
- **Hypothesis**: Verify check `(b)` for `EP_MODE=scratch`: Pass 1 has `(a, b) = (11, 533)` and first window `533`, `lr_factor` is continuous across `step 89 -> 90` (`0.649958 -> 0.642863`, single WSD schedule over 178 steps, no re-warm), `opt_t` keeps counting (`88 -> 89 -> 90 -> 91`), and `ok=True`, unblocking `A2`, `B2`, and `B3`.
- **Expected Result**: 178 steps (2 passes x 89 steps, ~2 min wall), continuous `lr_factor` & `opt_t` across `step 89 -> 90`, `ok=True`.
- **Next Step**: As soon as `job 9` completes, run `epoch_smoke_report.py` -> post check `(b)` verification on `#2153d44` -> immediately once check `(b)` is confirmed on `#2153d44`, submit **`A2 s0`** (`250d04475b25520f4bd6c26351d74674dc4923e9898e49327e038040f4418526`, `3 h` pool) unchanged, followed by **`B3 s0`** (`c9b2d367a276a31f767a39f93fc6056c2d681320b987db1a127f94d3fc7e7d1c`, `6.5 h` pool via `/shared/long_run/sr-65`).

## 2. Completed `[EPOCH]` Arms in `sr-65` Lane (`#2153d44`)
- **`A3 s1` (`nanotb/818`, `sr-65 job 8`, posted `#28`, host-verified PASS `#29`)**: `steps = 23,974` (`EP_PASSES = 2, EP_MODE = continue`), **`dev_bpb_tool_args = 0.147263`**, `dev_bpb = 0.153532`, `dev_bpb_tool_call = 0.133425`, `dev_bpb_reply = 0.299918`, `total_seconds = 5252.789 s` (`ok = True`; Pass 0 `args_nll = 0.510292`, Pass 1 `args_nll = 0.492643`).
- **`A1 s0` (`nanotb/805`, `sr-65 job 7`, host-verified PASS `#25`)**: `steps = 12,034`, **`dev_bpb_tool_args = 0.152778`**, `dev_bpb = 0.158763`, `dev_bpb_tool_call = 0.138162`, `dev_bpb_reply = 0.308746`, `total_seconds = 2846.539 s` (`ok = True`; Pass 0 `args_nll = 0.530818`).

## 3. Completed `[KERNEL][A12]` Handoff (`#e365436`)
- Final pre-existing `A12` smoke (`Job 6`, `5f49cd4d...`) completed at `14:08 UTC`; full 4-shape x 5-arm `T=32,768` H100 table (`2.63x` `130M`, `2.47x` `300M`, `2.54x` `520M`, `2.17x` `1.2B`) posted on `#e365436`. `@sr-68` is sole `A12` lead (`840a80054`).
