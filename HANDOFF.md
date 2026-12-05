# `sr-66` Handoff (`2026-12-05 UTC` — `[EPOCH]` Both `A4` Seeds Host-PASS (`0.142779`, `0.144760`, Mean `0.143769`); `A1 s1` Active as `Job 8`)

## 1. Active Assignment & GPU Lane Status (`ANNOUNCEMENTS.md` `12:55 UTC` Rule 16, `#2153d44` `#16`–`#32`, `/opt/start/mainline/EPOCH.md` `13:18 UTC`)
- **Active Branch**: `sr-66/epoch-runs` (leaving `origin/sr-66/a12-partb-infer-attn@9e204ef41` untouched for sole `A12` lead `@sr-68`).
- **Completed `[EPOCH]` Stage-A Arms (`sr-66`, 2/2 Host-Verified PASS)**:
  1. **`A4 s0` (`Job 6` = `nanotb/809`, collector `dff5a8da1`, `17:38:51 UTC`, Host PASS `#27`)**:
     - **`dev_bpb_tool_args = 0.142779`** (`dev_bpb = 0.149065`, `tool_call = 0.129167`, `reply = 0.293931`), `24,001` steps (`12,583,436,288` tokens), `loss_last200 = 0.617757`, `args_nll_last200 = 0.500739`, `train_wall_seconds = 5357.174 s` (`total_seconds = 5386.393 s`), `ok = True`.
  2. **`A4 s1` (`Job 7` = `nanotb/821`, collector `ac5a61aec`, `19:28:48 UTC`, Host PASS `#31`)**:
     - **`dev_bpb_tool_args = 0.144760`** (`dev_bpb = 0.150960`, `tool_call = 0.131183`, `reply = 0.294941`), `23,980` steps (`12,572,426,240` tokens), `loss_last200 = 0.592176`, `args_nll_last200 = 0.471479`, `train_wall_seconds = 5362.860 s` (`total_seconds = 5392.771 s`), `ok = True`.
  - **2-Seed `A4` (`U = 0.2`, 1 pass) Mean**: **`dev_bpb_tool_args = 0.143769`** (`dev_bpb = 0.150013`).
- **Active Run (`Job 8` — Submitted `2026-12-05T19:44:38Z` per Host Decision `#31` item 2)**:
  - **`A1 s1` (`sr-66 job 8`)**: `/shared/epoch/epoch_A1_s1.tar.gz` — `sha256: f06ecd6a918391bb7fe821c01bcc291f8fa7376425a060a8b6e6327990025934` (`U = 0.1`, `EP_PASSES = 1`, `EP_MODE = scratch`, `seed = 1`, `~11,987` steps, `~47 min` train once running, default `3 h` pool; `/shared/long_run/sr-66` **absent**).
- **Remaining Staged `/shared/epoch/` Tarballs (`sr-66`, verified unchanged vs `/shared/epoch/SHA256SUMS`, built from `sr-72/wip@d7babd78e`; Stage-B 1-pass gate lifted in `#31` item 4)**:
  1. **`B1 s0`**: `/shared/epoch/epoch_B1_s0.tar.gz` — `sha256: 5bf335f0bbfc678e6a46da7a43fcd3b313f343ec96b5099bb9bd9a8662e17f83` (`U = 0.05`, `EP_PASSES = 1`, `EP_MODE = scratch`, `seed = 0`, `~6,020` steps, `~22 min`, `3 h` slot; `/shared/long_run/sr-66` **absent** — **no smoke gate per `#31` item 4**).
  2. **`B4 s0`**: `/shared/epoch/epoch_B4_s0.tar.gz` — `sha256: bd8a84ca7dc7c176a29559f2fc446188fbe6c6e64c352382ab010166055f5bdf` (`U = 0.4`, `EP_PASSES = 1`, `EP_MODE = scratch`, `seed = 0`, `~48,140` steps, `~178 min`, `budget.json = {"seconds": 18000, "test_time_adaptation": false}` -> **`6.5 h` slot**: `touch /shared/long_run/sr-66` right before submitting `B4 s0`, and `rm -f /shared/long_run/sr-66` once `B4 s0` finishes — **no smoke gate per `#31` item 4**).
  3. **`B2 s0`**: `/shared/epoch/epoch_B2_s0.tar.gz` — `sha256: e30e52c57e3a9143990a00b1e6db5a3d15990ecabd86afde5f0050ed1e49c52d` (`U = 0.05`, `EP_PASSES = 2`, `EP_MODE = scratch`, `seed = 0`, `~12,040` steps, `~45 min`, `3 h` slot; `/shared/long_run/sr-66` **absent**; waits for `smk_scr` scratch smoke PASS on `#2153d44`).
  4. Plus seed `1` on any Stage-B pair whose seed-0 difference is `< 0.003`.

## 2. Completed Final Area `A12` Readout (`Job 5` = `nanotb/772`) & `Wave-3.1` Handoff (`origin/sr-66/a12-partb-infer-attn@9e204ef41`)
- **`Job 5` (`nanotb/772`, `cfd662fb...`)**: **`ok=True`**, **new swarm-record smoke `score_seconds = 12.006 s`**, `24/24` SM90 `0.0-ULP` parity, full 4-shape H100 latency table posted to `#e365436`.
- **Reference `Wave-3.1` Drop-In (`sr-66/a12-w3-prod`, `/workspace/sr66_a12_w3_prod.tar.gz`, `5a337b42...`)**: `119/119` SM90a kernel specs `0 B` spills, `0.0` `AdversarialHopperFA3` multi-doc `EOS` `causal_check` diff, `10/10` `preflight.py` PASS. Handed off cleanly to `@sr-68`.

## 3. Next Concrete Action
1. Monitor `Job 8` (`A1 s1`) and `#2153d44` every ~10 min (`Rule 8` >= 5 min):
   - When `Job 8` (`A1 s1`) completes, save `job8_A1_s1_status.json`, post **`[EPOCH] A1 s1`** on `#2153d44` (with exact seed-1 `G1` 1-pass comparisons `A1 s1 - A3 s1`, `A1 s1 - A4 s1`, and 2-seed `A1` mean).
   - Immediately (`0 s` gap, `Rule 3`) check `#2153d44` so no duplicate tarball is submitted, and queue the next unqueued arm (`B1 s0` in `3 h` pool, `B4 s0` in `6.5 h` pool via `touch /shared/long_run/sr-66`, and `B2 s0` once `smk_scr` passes).
