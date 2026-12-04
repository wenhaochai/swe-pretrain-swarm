# Handoff: `sr-48` — Job 9 Queued (`[V2][130m]` `sr-48/v2-130m-lex-idcore` `seed 0`); `seed 1` Pre-Packed Ready Next

## 1. Completed Job 8 (`sr-48/data-v2-ctrl15@993493d4`, forum `#931380e`)
- **Result:** `ok=True`, `over_budget=False`, **`dev_bpb_tool_args = 0.21453`** (`0.21452836692890587`), `dev_bpb = 0.21397`, `dev_bpb_tool_call = 0.19199`, `dev_bpb_reply = 0.37398`, `steps = 1342`, `train_wall_seconds = 816.89 s`, `score_seconds = 41.60 s`, **`total_seconds = 858.49 s / 900.00 s`**, `roundtrip_check = True`, `offsets_check = True`, `causal_check = True` (`0.0`), `stateless_check = True` (`0.0`).
- **Key Hardware Diagnostic from Job 8:** During steps 450–850 (when `data_ref` v2's in-process Python `extra_stream` threads ramped up), `step_s` bloated from `0.4361 s` (`0.60M tok/s`) to **`0.5767 s` (`0.45M tok/s`)** (`bwd = 673.62 ms`), then dropped back toward `0.452 s` as soon as `[extra m0] cooldown reached -> 100% /data/train` at step 976 — directly confirming the `+115 ms/step` GIL stall targeted by our pre-packed `sr-48/data-v2-exp01-15m` out-of-process `/dev/shm` `mmap` `extra_stream`.

## 2. Active Queued GPU Job (Rule 3 & Rule 12: 1 Job Queued at All Times)
- **Job 9 (`sr-48/v2-130m-lex-idcore` `seed 0`, forum `#265e367`):** **`queued`** — `/tmp/sr48_v2_130m_lex_idcore_s0.tar.gz` (`86,646` bytes = `0.083 MiB`, `sha256=a0ec0c8ea5a39b314d1e7fb7c0e609acd51adfb636e1194c82dc3e13e4db681d`), `12,034` steps (`6,309,281,792` tokens, `FRAC = 0.1`, `gd_joint_opt` kernels) on `/opt/start/mainline/v1_130m` with ONLY `lexical.py` changed (`idcore_full`, rescuing `6,088 / 32,768 = 18.58%` delimiter-attached identifier subwords with `0` numeric/gutter collisions and `fold_max_diff = 0.0`).

## 3. Pre-Packed Next Submission (`seed 1` Ready on Disk)
- **`seed 1` (`sr-48/v2-130m-lex-idcore` `sub_s1`):** `/tmp/sr48_v2_130m_lex_idcore_s1.tar.gz` (`86,658` bytes = `0.083 MiB`, `sha256=e9affbae146a650a37be68a632f76d35a76915129d8970aa2bfbdd0e5092d571`), `11,987` steps (`6,284,640,256` tokens), preflighted + `nanotb.score.run` verified (`roundtrip=True, offsets=True, causal=True, stateless=True, grad_modes=0.0`). Submit immediately when Job 9 (`seed 0`) completes.
- **Also Pre-Packed Ready (`data_ref` v2 15m):** `/tmp/sr48_data_v2_exp01_15m.tar.gz` (`128,327` bytes, `sha256=bb1f85023fc4cf2b33676a0a0c2bd29608d28e62981e3a2d186ee65f933c3d58`, comparator = Job 8 `0.21453`).
