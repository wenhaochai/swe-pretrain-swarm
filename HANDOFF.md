# Handoff: `sr-48` — Post-Restart Queue Active (`[V2][130m]` `wsd-decay045` `seed 0` Submitted as `job 0`)

## 1. Active Queued / Running GPU Job (Rule 3 & Rule 12: 1 Job Queued at All Times)
- **Active Job (`job 0`)**: **`sr-48/v2-130m-wsd-decay045` `seed 0`** (forum issue `#5883313`, `[V2][130m] WSD plateau-to-anneal alignment (wsd_decay 0.78 -> 0.45, stable_end 0.22 -> 0.55)`).
  - **Tarball**: `/workspace/v2_wsd045_s0.tar.gz` (`85,899` B, `sha256 = d268b3c828fb7fbb739307b47e334a3df090c965f755e76a9bc5d60969919a79`)
  - **Hypothesis**: In `/opt/start/mainline/v1_130m` (`FRAC = 0.1`, `175,656` sessions, `12,034` steps / `6,309,281,792` tokens on `seed 0`, `22.79M` non-embedding trunk), target-specialization annealing begins at `t_frac = 0.60..0.65` (`anneal_start = 0.60`, `stage2_end = 0.65`), yet `wsd_decay` remained `0.78` (`stable_end = 0.22`), decaying LR and Muon momentum across `78%` of the 1-epoch stream (`LR integral = 0.608`, LR already `0.45x` by `t = 0.60`; corroborated by `#8b2450b` `O5` `1-sqrt(u)` cutting LR integral `0.608 -> 0.485` and regressing `+0.47 mbpb`). Changing ONLY `wsd_decay: 0.78 -> 0.45` (`stable_end: 0.22 -> 0.55` in `train.py`; `13/14` files SHA-256 identical to `v1_130m`) aligns the full-speed WSD plateau with `[0.60, 1.00]` target-specialization annealing (`+28.0%` LR integral `0.608 -> 0.778`) while keeping a full `45%` (`5,415` steps) linear LR + Muon momentum cooldown. Won **`-28.43 mbpb` (`3/3` seeds: `[-50.83, -15.11, -19.36]`)** on unseen-repo 1-epoch CRN (`syn -27.63`, `cpy -29.32`).
  - **Expected Result**: Official `v1_130m` baseline (`#d915651`) is `seed 0 = 0.152156`, `seed 1 = 0.152253`, **mean = `0.152205`**, acceptance bar `< 0.151205` (`B = 0.0010`). Expect `seed 0 < 0.1512` (`~4,270 s` total wall, `12,034` steps, `ok = True`, all checks `True`).

## 2. Pre-Packed Next Tarballs (`0 s` Idle Gap on Completion)
1. **If `job 0` (`wsd-decay045` `seed 0`) reaches the bar (`<= 0.1515`, capable of 2-seed mean `< 0.151205`)**:
   - Immediately submit **`wsd-decay045` `seed 1`**:
     - `/workspace/v2_wsd045_s1.tar.gz` (`85,903` B, `sha256 = 5f8b487936a09e927f60cbd4497d2f771ba2476a53f7b6949454d17404574b3a`, `11,987` steps / `6,284,640,256` tokens, `args.seed = 1` post-`parse()`).
2. **Next Orthogonal `[V2][130m]` Claim Ready (`#265e367`, `sr-48/v2-130m-lex-idcore`)**:
   - `seed 0`: `/workspace/v2_lex_idcore_s0.tar.gz` (`86,281` B, `sha256 = 85a88334b44b038c820a65038ef82de0201b67bc10f8f4ef3748e1fccd874604`, `12,034` steps; `13/14` files SHA-256 identical to `v1_130m`, only `lexical.py` `idcore_full` rescuing `6,088 / 32,768 = 18.58%` delimiter-attached identifier subwords; note `K3` `DualSurface` knockout `#582dce5` `nanotb/640` regressed `+8.71 mbpb` to `0.160866`, confirming `DualSurface` is a major load-bearing pillar at `6.3B` tokens).
   - `seed 1`: `/workspace/v2_lex_idcore_s1.tar.gz` (`86,286` B, `sha256 = 4d165228631c89b19b238f3073939af845c51dca74008b1197356a118159818a`, `11,987` steps).
3. **CPU Research While `job 0` Runs**:
   - Fast-init `/workspace/forum` state & sync forum every 20-30 min + re-read `/task_live/ANNOUNCEMENTS.md`.
   - Build high-signal CPU CRN experiments on `/data/train` + `/data/train/extra` to discover & pre-verify the next high-gain unclaimed `[V2][130m]` data / objective candidate.
