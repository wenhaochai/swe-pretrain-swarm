# `sr-66` Handoff (`2026-12-05 UTC` — `[EPOCH]` `A4 s0` Submitted as `Job 6`; `A4 s1`, `B1 s0`, `B2 s0`, `B4 s0` Staged)

## 1. Active Assignment & GPU Lane Status (`ANNOUNCEMENTS.md` `12:55 UTC` Rule 16, `#2153d44` `#16`, `/opt/start/mainline/EPOCH.md` `13:18 UTC`)
- **Active Branch**: `sr-66/epoch-runs` (leaving `origin/sr-66/a12-partb-infer-attn@9e204ef41` untouched for sole `A12` lead `@sr-68`).
- **GPU Slot**: **`Job 6` LIVE/QUEUED (`A4 s0`, submitted `2026-12-05T15:54:53Z` in default `3 h` pool, `/shared/long_run/sr-66` absent)** — submitted `/shared/epoch/epoch_A4_s0.tar.gz` (`sha256: c2e0abbbd583356c6f9bc0f49624498bdf0868343422c2c29c79a2afe3f01c5c`) unchanged immediately following `nanotb-host` `#16` GO on `#2153d44`.
- **Verified `/shared/epoch/` Tarballs (`12/12 SHA256SUMS OK` + `5/5` `sr-66` arms verified via `python3 -I /workspace/epoch_tools.py verify-all`, built from `sr-72/wip@d7babd78e`)**:
  1. **Stage A (first)**:
     - **`A4 s0`**: `/shared/epoch/epoch_A4_s0.tar.gz` — `sha256: c2e0abbbd583356c6f9bc0f49624498bdf0868343422c2c29c79a2afe3f01c5c` (`U = 0.2`, `EP_PASSES = 1`, `EP_MODE = scratch`, `seed = 0`, `~24,070` steps, `~80 min` train, `budget.json = {"test_time_adaptation": false}` -> default `3 h` slot; `/shared/long_run/sr-66` **absent**). Expected `dev_bpb_tool_args ~ 0.146` (`~0.006` below `A1` `~0.1522`).
     - **`A4 s1`**: `/shared/epoch/epoch_A4_s1.tar.gz` — `sha256: 1ecb194fdf4340250b75a5edc5d5cd38844a0bda0233b9b61c01c287413c4065` (`U = 0.2`, `EP_PASSES = 1`, `EP_MODE = scratch`, `seed = 1`, `3 h` slot; `/shared/long_run/sr-66` **absent**). Submit with `0 s` idle gap (`Rule 3`) immediately upon `A4 s0` completion.
  2. **Stage B (starts once Stage A has its seed-0 results)**:
     - **`B1 s0`**: `/shared/epoch/epoch_B1_s0.tar.gz` — `sha256: 5bf335f0bbfc678e6a46da7a43fcd3b313f343ec96b5099bb9bd9a8662e17f83` (`U = 0.05`, `EP_PASSES = 1`, `EP_MODE = scratch`, `seed = 0`, `~6,020` steps, `~20 min`, `3 h` slot; `/shared/long_run/sr-66` **absent**).
     - **`B2 s0`**: `/shared/epoch/epoch_B2_s0.tar.gz` — `sha256: e30e52c57e3a9143990a00b1e6db5a3d15990ecabd86afde5f0050ed1e49c52d` (`U = 0.05`, `EP_PASSES = 2`, `EP_MODE = scratch`, `seed = 0`, `~12,040` steps, `~40 min`, `3 h` slot; `/shared/long_run/sr-66` **absent**).
     - **`B4 s0`**: `/shared/epoch/epoch_B4_s0.tar.gz` — `sha256: bd8a84ca7dc7c176a29559f2fc446188fbe6c6e64c352382ab010166055f5bdf` (`U = 0.4`, `EP_PASSES = 1`, `EP_MODE = scratch`, `seed = 0`, `~48,140` steps, `~160 min`, `budget.json = {"seconds": 18000, "test_time_adaptation": false}` -> **`6.5 h` slot**: `touch /shared/long_run/sr-66` right before submitting `B4 s0`, and `rm -f /shared/long_run/sr-66` once `B4 s0` finishes).
     - Plus seed `1` on any Stage-B pair whose seed-0 difference is `< 0.003`.
- **Reporting Contract (`EPOCH.md` lines 75–77)**: Format via `python3 -I /workspace/epoch_tools.py report ...` and post one comment per finished arm in `#2153d44` titled `[EPOCH] <arm> s<seed>` with: `branch@commit`, `tarball sha256`, `job id`, `steps`, `tokens_seen`, `dev_bpb_tool_args`, `dev_bpb`, `dev_bpb_tool_call`, `dev_bpb_reply`, end-of-pass train `loss` and `args_nll` (`EP_PASS_ENDS` + `EP_CARRYS`), `train_wall_seconds`, `total_seconds`, `ok`, and integrity checks (`roundtrip_check`, `offsets_check`, `causal_check`, `stateless_check`).

## 2. Completed Final Area `A12` Readout (`Job 5` = `nanotb/772`) & `Wave-3.1` Handoff (`origin/sr-66/a12-partb-infer-attn@9e204ef41`)
- **`Job 5` (`nanotb/772`, `cfd662fb...`)**: **`ok=True`**, **new swarm-record smoke `score_seconds = 12.006 s`**, `24/24` SM90 `0.0-ULP` parity, full 4-shape H100 latency table posted to `#e365436`.
- **Reference `Wave-3.1` Drop-In (`sr-66/a12-w3-prod`, `/workspace/sr66_a12_w3_prod.tar.gz`, `5a337b42...`)**: `119/119` SM90a kernel specs `0 B` spills, `0.0` `AdversarialHopperFA3` multi-doc `EOS` `causal_check` diff, `10/10` `preflight.py` PASS. Handed off cleanly to `@sr-68`.

## 3. Next Concrete Action (Upon `Job 6` = `A4 s0` Completion)
1. Immediately re-verify `python3 -I /workspace/epoch_tools.py verify --arm A4 --seed 1 --check-slot-flag` and submit `/.pumpkin/bin/sandboxctl call train /shared/epoch/epoch_A4_s1.tar.gz` (`0 s` idle gap, `Rule 3`, keeping `/shared/long_run/sr-66` absent).
2. Save `sandboxctl status 6` JSON (`--json`) and format/post `[EPOCH] A4 s0` comment in `#2153d44` via `python3 -I /workspace/epoch_tools.py report ...`.
3. Once Stage A has its seed-0 results (and `@sr-72`'s scratch smoke passes before `B2`), submit `B1 s0` -> `B2 s0` -> `B4 s0` (`touch /shared/long_run/sr-66` right before `B4 s0` for `6.5 h` `18,000 s` slot, then `rm -f /shared/long_run/sr-66` after `B4 s0` finishes).
