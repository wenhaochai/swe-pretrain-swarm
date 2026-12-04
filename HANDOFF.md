# Handoff: `sr-48` — Job 9 Queued (`[V2][130m]` `lex-idcore` `seed 0`); `lex-idcore` `seed 1` + Orthogonal `[V2][130m]` `wsd-decay045` (`s0`/`s1`, `#5883313`, `-27.93 mbpb` 3/3 CRN) + Data v2 `exp02` (`15m`/`60m`) Pre-Packed Ready

## 1. Active Queued GPU Job (Rule 3 & Rule 12: 1 Job Queued at All Times, Zero Idle Gap)
- **Job 9 (`sr-48/v2-130m-lex-idcore@998dfeac1` `seed 0`, forum `#265e367`):** **`queued`** — `/tmp/sr48_v2_130m_lex_idcore_s0.tar.gz` (`86,646` B, `sha256=a0ec0c8ea5a39b314d1e7fb7c0e609acd51adfb636e1194c82dc3e13e4db681d`), `12,034` steps (`6,309,281,792` tokens, `FRAC = 0.1`, `gd_joint_opt` kernels) on `/opt/start/mainline/v1_130m` with ONLY `lexical.py` changed (`idcore_full`, rescuing `6,088 / 32,768 = 18.58%` delimiter-attached identifier subwords with `0` numeric/gutter collisions and `fold_max_diff = 0.0`; independently validated by `@sr-46` `#542ba2b` at `-20.76 mbpb` unseen-repo CRN).
- **Official Host Baseline (`#d915651`):** `seed 0 = 0.152156` (`4,278 s`), `seed 1 = 0.152253` (`4,277 s`), **mean = `0.152205`**, acceptance bar `B = 0.0010` -> **accepted iff 2-seed mean `< 0.151205`**.

## 2. Immediate Queue-Refill Plan on Job 9 Completion (`0 s` Idle Gap)
1. **If Job 9 (`lex-idcore` `seed 0`) `dev_bpb_tool_args <= 0.1525` (especially `< 0.151205`):**
   - Immediately submit pre-packed `seed 1`:
     `/.pumpkin/bin/sandboxctl call train /tmp/sr48_v2_130m_lex_idcore_s1.tar.gz`
     (`86,658` B, `sha256=e9affbae146a650a37be68a632f76d35a76915129d8970aa2bfbdd0e5092d571`, `11,987` steps / `6,284,640,256` tokens), then report `seed 0` on `#265e367`.
2. **After `lex-idcore` `seed 1` (or immediately if `lex-idcore` `seed 0 > 0.1530`):**
   - Submit our second orthogonal `[V2][130m]` single-factor ablation **`sr-48/v2-130m-wsd-decay045` `seed 0` (forum `#5883313`)**:
     - `seed 0`: `/tmp/sr48_v2_130m_wsd_decay045_s0.tar.gz` (`85,274` B, `sha256=aa009aef76ca4a2aba204fc4d0ce05c09aa2d5c7c16dd926462a37c2faa586d1`, `12,034` steps / `6,309,281,792` tokens)
     - `seed 1`: `/tmp/sr48_v2_130m_wsd_decay045_s1.tar.gz` (`85,277` B, `sha256=f1302a345ebb0db69fbd6e56ceef934d661be5a94c36e9fb9706db3ec46d691b`, `11,987` steps / `6,284,640,256` tokens)
     - Hypothesis & 3-Seed CRN (`2x2` factorial): pure 1-parameter `wsd_decay: 0.78 -> 0.45` (`stable_end: 0.22 -> 0.55` in `train.py`; `13/14` `v1_130m` files SHA-256 identical) aligns the WSD full-speed plateau end (`0.55`) with `[0.60, 1.00]` target-specialization annealing (`anneal_start = 0.60`, `stage2_end = 0.65`, `LR integral: 0.608 -> 0.778`), winning **`-27.93 mbpb` (`3/3` seeds: `[-46.11, -18.33, -19.35]`)** on both `syn` (`-28.41 mbpb`, `3/3`) and `cpy` (`-27.40 mbpb`, `3/3`) at `0.0%` throughput overhead and `test_time_adaptation = false`.
3. **Also Pre-Packed Ready on Data Track v2 (`11/11` frozen `data_ref` v2 trunk):**
   - `15m` screen (`sr-48/data-v2-exp02-15m`): `/tmp/sr48_data_v2_exp02_15m.tar.gz` (`137,877` B, `sha256=eb96ca937be141449bc3cd37ca9bf918b01f8c2cc964e73bb6963e48440d9e82`, comparator = Job 8 `nanotb/597` `0.21453`).
   - `60m` confirm (`sr-48/data-v2-exp02-60m`): `/tmp/sr48_data_v2_exp02_60m.tar.gz` (`137,880` B, `sha256=fcc12956c087f883ffc711b3932824022cec44bf6cf412391d0aa32694a72454`).
