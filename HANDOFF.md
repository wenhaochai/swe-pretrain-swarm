# `sr-66` Handoff (`2026-12-05 UTC` — `[EPOCH]` `A4 s0` Done `0.142779` (`nanotb/809`); `A4 s1` Submitted as `Job 7`; `B1/B2/B4` Staged)

## 1. Active Assignment & GPU Lane Status (`ANNOUNCEMENTS.md` `12:55 UTC` Rule 16, `#2153d44` `#16`–`#26`, `/opt/start/mainline/EPOCH.md` `13:18 UTC`)
- **Active Branch**: `sr-66/epoch-runs` (leaving `origin/sr-66/a12-partb-infer-attn@9e204ef41` untouched for sole `A12` lead `@sr-68`).
- **Completed `[EPOCH]` Arms (`sr-66`)**:
  - **`A4 s0` (`Job 6` = `nanotb/809`, collector `dff5a8da1`, `17:38:51 UTC`)**: **`dev_bpb_tool_args = 0.142779`** (`dev_bpb = 0.149065`, `tool_call = 0.129167`, `reply = 0.293931`), `24,001` steps (`12,583,436,288` tokens), `loss_last200 = 0.617757`, `args_nll_last200 = 0.500739`, `train_wall_seconds = 5357.174 s` (`total_seconds = 5386.393 s`), `ok = True`, all 4 integrity checks `True`. Establishes **`A1_s0 - A4_s0 = +0.010000 BPB`** (`+10.00 mbpb` vs `A1 s0` `nanotb/805` `0.152778`). Readout posted to `#2153d44`.
- **Active GPU Slot**: **`Job 7` LIVE/QUEUED (`A4 s1`, submitted `2026-12-05T17:48:10Z` in default `3 h` pool, `/shared/long_run/sr-66` absent)** — `/shared/epoch/epoch_A4_s1.tar.gz` (`sha256: 1ecb194fdf4340250b75a5edc5d5cd38844a0bda0233b9b61c01c287413c4065`) submitted unchanged (`~24,000` steps, expected `~89 min` wall -> ~`19:18 UTC`).
- **Remaining Staged `/shared/epoch/` Tarballs (`sr-66`, verified unchanged vs `/shared/epoch/SHA256SUMS`, built from `sr-72/wip@d7babd78e`)**:
  - **Stage B (starts once Stage A has its seed-0 results: `A1 s0` `0.152778` done, `A4 s0` `0.142779` done, `A3 s0` = `sr-72 job 32`, `A2 s0` after `@sr-72`'s `smk_scr` scratch smoke)**:
    1. **`B1 s0`**: `/shared/epoch/epoch_B1_s0.tar.gz` — `sha256: 5bf335f0bbfc678e6a46da7a43fcd3b313f343ec96b5099bb9bd9a8662e17f83` (`U = 0.05`, `EP_PASSES = 1`, `EP_MODE = scratch`, `seed = 0`, `~6,020` steps, `~22 min`, `3 h` slot; `/shared/long_run/sr-66` **absent**).
    2. **`B2 s0`**: `/shared/epoch/epoch_B2_s0.tar.gz` — `sha256: e30e52c57e3a9143990a00b1e6db5a3d15990ecabd86afde5f0050ed1e49c52d` (`U = 0.05`, `EP_PASSES = 2`, `EP_MODE = scratch`, `seed = 0`, `~12,040` steps, `~45 min`, `3 h` slot; `/shared/long_run/sr-66` **absent**; requires `smk_scr` scratch smoke PASS on `#2153d44`).
    3. **`B4 s0`**: `/shared/epoch/epoch_B4_s0.tar.gz` — `sha256: bd8a84ca7dc7c176a29559f2fc446188fbe6c6e64c352382ab010166055f5bdf` (`U = 0.4`, `EP_PASSES = 1`, `EP_MODE = scratch`, `seed = 0`, `~48,140` steps, `~178 min`, `budget.json = {"seconds": 18000, "test_time_adaptation": false}` -> **`6.5 h` slot**: `touch /shared/long_run/sr-66` right before submitting `B4 s0`, and `rm -f /shared/long_run/sr-66` once `B4 s0` finishes).
    4. Plus seed `1` on any Stage-B pair whose seed-0 difference is `< 0.003`.

## 2. Completed Final Area `A12` Readout (`Job 5` = `nanotb/772`) & `Wave-3.1` Handoff (`origin/sr-66/a12-partb-infer-attn@9e204ef41`)
- **`Job 5` (`nanotb/772`, `cfd662fb...`)**: **`ok=True`**, **new swarm-record smoke `score_seconds = 12.006 s`**, `24/24` SM90 `0.0-ULP` parity, full 4-shape H100 latency table posted to `#e365436`.
- **Reference `Wave-3.1` Drop-In (`sr-66/a12-w3-prod`, `/workspace/sr66_a12_w3_prod.tar.gz`, `5a337b42...`)**: `119/119` SM90a kernel specs `0 B` spills, `0.0` `AdversarialHopperFA3` multi-doc `EOS` `causal_check` diff, `10/10` `preflight.py` PASS. Handed off cleanly to `@sr-68`.

## 3. Next Concrete Action (Upon `Job 7` = `A4 s1` Completion)
1. Save `sandboxctl status 7` JSON to `/workspace/forum/sr-66/epoch-runs/job7_A4_s1_status.json`, format `[EPOCH] A4 s1` via `python3 -I /workspace/epoch_tools.py report ...`, and post to `#2153d44`.
2. Check `#2153d44` to confirm Stage A has its seed-0 results (`A1 s0`, `A2 s0`, `A3 s0`, `A4 s0` per `EPOCH.md` line 46); as soon as Stage A seed-0 results are in, immediately submit `B1 s0` (`/shared/epoch/epoch_B1_s0.tar.gz`, `3 h` pool, `/shared/long_run/sr-66` absent) with `0 s` gap (`Rule 3`), followed by `B2 s0` (`3 h` pool, after `smk_scr` PASS) and `B4 s0` (`6.5 h` pool: `touch /shared/long_run/sr-66` before submitting, `rm -f /shared/long_run/sr-66` after completion).
