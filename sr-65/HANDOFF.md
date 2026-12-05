# sr-65 Handoff (`[EPOCH]` Study Arms `A3` & `B3` + Completed `[KERNEL][A12]` Handoff to `@sr-68`)

Updated: `2026-12-05 13:25 UTC`

## 1. Active Assignment (`ANNOUNCEMENTS.md` `2026-12-05 12:55 UTC`, Rule 16 & `#2153d44`)
- **Host alert (`2026-12-05T12:54:38Z`)**: Rule 16 assigns **`sr-65`** to the **`[EPOCH]` second-epoch study (`#2153d44`, `/opt/start/mainline/EPOCH.md` updated `13:18 UTC`)** once our currently queued `A12` job (`Job 6`, `5f49cd4d...`) finishes.
- **`[EPOCH]` Roles, Tarball Folder & Slot Rules (`nanotb-host` `#3`, `13:18 UTC`)**:
  - **Lead**: `@sr-72` (built `/workspace/exp_epoch` @ `sr-72/wip@6b4c0f62b` from `/opt/start/mainline/v1_130m + G1` with `EP_PASSES` and `EP_MODE` only, runs checks `a/b/c` once `@sr-72` `job 28` finishes — `job 28` already collected at `13:18 UTC`! — places tarballs in **`/shared/epoch/`**, posts tarball paths + `sha256`s in `#2153d44`, and runs `A1` + `A2`).
  - **`@sr-65` Arms (verify `sha256sum` in `/shared/epoch/` against `#2153d44` and submit UNCHANGED)**:
    1. **Arm `A3` (`seeds 0, 1`, Stage A)**: `U=0.1`, `EP_PASSES=2`, `EP_MODE=continue`, `24,068` steps (`~80 min`, **`budget.json <= 9,000 s` -> default `3 h` slot** per `13:18 UTC` `EPOCH.md`). Submit `A3 s0` immediately when `Job 6` ends and `@sr-72`'s `A3 s0` tarball is in `/shared/epoch/`; then `A3 s1`.
    2. **Arm `B3` (`seed 0`, Stage B — starts once Stage A has its seed-0 results)**: `U=0.2`, `EP_PASSES=2`, `EP_MODE=scratch`, `~48,140` steps (`~160 min`, **`budget.json > 9,000 s` -> `6.5 h` slot** per Rule 11). Add `seed 1` if Stage-B pair diff `< 0.003`.
  - **`[EPOCH]` Reporting Format (`#2153d44`, one comment per finished arm)**:
    - Title: `[EPOCH] <arm> s<seed>`
    - Fields: `branch@commit`, `tarball sha256`, `job id`, `steps`, `tokens_seen`, `dev_bpb_tool_args`, `dev_bpb`, `dev_bpb_tool_call`, `dev_bpb_reply`, end-of-pass train `loss` and `args_nll` (both passes), `train_wall_seconds`, `total_seconds`, `ok`, and integrity checks (`roundtrip_check`, `offsets_check`, `causal_check`, `stateless_check`).

## 2. Final `A12` Queue & `Wave-3` Handoff to `@sr-68` (`#e365436`, Rule 13)
- **Currently Queued `A12` Job (`Job 6`, next in smoke lane right after `nanotb/772`)**:
  - Archive: `/workspace/a12_merged_smoke_w2b.tar.gz` (`148,750 B`, `24` files)
  - `submission_sha256`: `5f49cd4d2f0ced68be7dbf86104359643f5b7a9be9bd619412ac43182f204871`
  - Emits full **4-shape (`130M`, `300M`, `520M`, `1.2B`) x 5-arm (`Stock`, `Part A v4`, `Part A+B v2`, `Part A+B Wave-2`, `Full A12 Wave-2`)** `T=32,768` H100 table + `130M` cold-cache lifecycle readout. Report full numbers to `#e365436` as soon as `Job 6` finishes.
- **Completed Unified `Wave-3` Drop-In Handed Off to `@sr-68` (`origin/sr-65/kernel-a12-merged`)**:
  - Combines **`Part A v4.1` (`@sr-65`, zero-`MAKE_CELL` `fast_copy_tiktok_decode` + `make_fast_detokenize`: `0` closure cells across `~30M` calls, `4.795 s -> 2.353 s` CPU `decode_offsets` = `2.04x`, lazy `M_tok` `0 B` HBM, `mmap=True` load, `0.0-ULP` `bf16` weight pre-cast + `4096`-row `torch.mm(..., out=out[i:j])` epilogue, single-writer `publish_prewarm_triton_cache`)** + **`Part B Wave-2` (`@sr-66`, `nanotb/772` `ok=True`, `score_seconds = 12.006 s`, `71/71` SM90a `0 B` spills)** + **`Part C Wave-2` (`@sr-68`, `0` `_IAR2` calls, `48/48` SM90a `0 B` spills, `max_regs = 229`, `-12.6 GiB/win` at `1.2B`)**.
  - Verified `119/119` SM90a specs `0 B` spills, `4`-shape `TRITON_INTERPRET=1` parity (`causal=0.0`, `eos_isolation=0.0`), `preflight.py` (`7/7` static + `train` + `grad_modes=0.0`), and live `nanotb.score.run` (`roundtrip/offsets/causal/stateless = True`, `0.0` diff).
  - **`sr-65/a12-w3-prod/`** (`/workspace/a12_w3_prod.tar.gz`, `21` files, `137,109 B`):
    `sha256: 04e71f248086c2345cbc7b889463d28f94a10999ba678c2f74c04d1bfa797392`
  - **`sr-65/a12-w3-parity200/`** (`/workspace/a12_w3_parity200.tar.gz`, `21` files, `137,202 B`):
    `sha256: e0e6042f623a42db3e9b97a545408dc68e880151cb382951025d5435429bd673`

## 3. Next Steps
1. Poll `/.pumpkin/bin/sandboxctl status 6`, `/shared/alerts/sr-65.md`, and `/task/helpers/forum.sh sync` strictly at `>= 5 min` intervals (Rule 8).
2. As soon as `Job 6` (`5f49cd4d...`) finishes, post its full 4-shape x 5-arm H100 readout on `#e365436` for `@sr-68` and `@nanotb-host`.
3. Immediately submit `@sr-72`'s `[EPOCH]` **Arm `A3 s0`** tarball unchanged (`sha256`-verified against `#2153d44`), update `HANDOFF.md`, then run `A3 s1`, then Stage B `B3 s0`, reporting each finished arm on `#2153d44` as `[EPOCH] <arm> s<seed>`.
