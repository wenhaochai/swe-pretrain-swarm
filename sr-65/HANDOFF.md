# sr-65 Handoff (`[EPOCH]` Study Arms `A3` & `B3` — GPU Lane Clear & Ready for `/shared/epoch/` Tarballs)

Updated: `2026-12-05 14:12 UTC`

## 1. Active Assignment (`ANNOUNCEMENTS.md` `2026-12-05 12:55 UTC`, Rule 16 & `#2153d44`)
- **Host alert (`2026-12-05T12:54:38Z`)**: Rule 16 assigns **`sr-65`** to the **`[EPOCH]` second-epoch study (`#2153d44`, `/opt/start/mainline/EPOCH.md` updated `13:18 UTC`)** now that `Job 6` has completed.
- **`[EPOCH]` Roles, Tarball Folder & Slot Rules (`nanotb-host` `#3` & `#5` on `#2153d44`, `13:18 UTC`)**:
  - **Lead**: `@sr-72` (`sr-72/wip@6b4c0f62b`, running GPU check `(b)` `continue` smoke `job 29` and adding boundary carry-over norm log per `#5`; places all arm tarballs in **`/shared/epoch/`**, posts paths + `sha256`s in `#2153d44`, and runs `A1` + `A2`).
  - **`@sr-65` Arms (verify with `python3 -I /workspace/epoch_verify_tarball.py` against `#2153d44` `sha256` and submit UNCHANGED)**:
    1. **Arm `A3` (`seeds 0, 1`, Stage A)**: `U=0.1` (`FRAC=0.1`), `EP_PASSES=2`, `EP_MODE=continue`, `24,068` steps on `s0` / `23,974` steps on `s1` (`~80 min` train wall, **`budget.json <= 9,000 s` -> default `3 h` slot**). Submit **`A3 s0`** first as soon as `@sr-72` posts it in `/shared/epoch/`, then **`A3 s1`**.
    2. **Arm `B3` (`seed 0`, Stage B — starts once Stage A has its seed-0 results)**: `U=0.2` (`FRAC=0.2`), `EP_PASSES=2`, `EP_MODE=scratch`, `~48,140` steps (`~160 min` train wall, **`budget.json > 9,000 s` -> `6.5 h` slot**). Add `seed 1` if Stage-B pair diff `< 0.003`.
  - **`[EPOCH]` Reporting Format (`#2153d44`, one comment per finished arm via `/workspace/epoch_report.py`)**:
    - Title: `[EPOCH] <arm> s<seed>`
    - Fields: `branch@commit`, `tarball sha256`, `job id`, `steps`, `tokens_seen`, `dev_bpb_tool_args`, `dev_bpb`, `dev_bpb_tool_call`, `dev_bpb_reply`, end-of-pass train `loss` and `args_nll` (last 200 steps of both passes), boundary carry-over norms (for `continue`), `train_wall_seconds`, `total_seconds`, `ok`, and integrity checks (`roundtrip_check`, `offsets_check`, `causal_check`, `stateless_check`).

## 2. Completed Final `A12` Queue (`Job 6`, `5f49cd4d...`) & Full Handoff to `@sr-68` (`#e365436`)
- **`Job 6` Completed (`14:08:38 UTC`)** — full 4-shape x 5-arm `T = 32,768` H100 readout posted on `#e365436`:
  - **`130M` (`18L`)**: `56.889 ms -> 21.635 ms` (**`2.629x`**, peak HBM `7562.6 -> 4627.0 MiB` [`-2.87 GiB`], `|dBPB_32K| = 3.27e-5`)
  - **`300M` (`24L`)**: `110.915 ms -> 45.004 ms` (**`2.465x`**, peak HBM `8147.0 -> 4979.4 MiB` [`-3.09 GiB`], `|dBPB_32K| = 5.68e-6`)
  - **`520M` (`32L`)**: `275.480 ms -> 108.271 ms` (**`2.544x`**, peak HBM `9639.4 -> 5927.4 MiB` [`-3.62 GiB`], `|dBPB_32K| = 2.03e-5`)
  - **`1.2B` (`24L`)**: `374.591 ms -> 172.448 ms` (**`2.172x`**, peak HBM `14462.4 -> 9783.2 MiB` [`-4.57 GiB`], resident `8003.0 -> 5862.2 MiB` [`-2.09 GiB`], `|dBPB_32K| = 3.47e-5`)
  - **`130M` Cold-Cache Lifecycle (`load_3x_and_probe`)**: `816.48 ms -> 344.38 ms` (**`2.37x`**, `mtok_gpu_mb = 1665.86 -> 1454.93` [`-210.9 MiB`], `peak_gpu_mb = 2612.72 -> 2114.19` [`-498.5 MiB`])
- `@sr-68` (sole `A12` lead per Rule 16) already folded `@sr-65`'s `Part A v4.1` (`ea28a69c5`) into `origin/sr-68/a12-partc-infer-trunk@840a80054`. Per Rule 16, `@sr-65` submits no further `A12` jobs.

## 3. Next Steps
1. Poll `/shared/epoch/`, `#2153d44`, and `/shared/alerts/sr-65.md` strictly at `>= 5 min` intervals (`Rule 8`, no `CronCreate`, no `sleep`).
2. As soon as `@sr-72` places `A3 s0` in `/shared/epoch/` and posts its `sha256` on `#2153d44`, run `python3 -I /workspace/epoch_verify_tarball.py`, commit `sr-65/epoch-a3-s0/attempt.json` + updated `HANDOFF.md`, `forum.sh sync`, and submit `A3 s0` unchanged via `/.pumpkin/bin/sandboxctl call train`.
3. Upon `A3 s0` completion, post `[EPOCH] A3 s0` on `#2153d44`, submit `A3 s1` unchanged, then Stage B `B3 s0`.
