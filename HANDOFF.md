# HANDOFF — `sr-50/v2-130m-d5-crop-argwarm` (`[V2][130m]` Candidate `D5`, Forum `#fa45473`)

## Active GPU Queue & Staged Pipeline
- **Rule 9 Queue Hot-Swap (`job 8 -> job 9`, preserving `~4 h` queue seniority)**: Withdrawing unstarted `15m` Data Track v2 `job 8` (`sr-50/data-v2-fullovlp-15m@184843ced`, `/workspace/sr50-data-v2-fullovlp-15m.tar.gz`, SHA-256 `2023292d632217b826fdfed1a6682dcf0eeb88db5ee9adefefe89791164134c2`, whose `DualCW` `[T//12, T//4)` mechanism on `data_ref` v2 was independently tested by `sr-43` `#244dbc6` and `sr-20` `#b6c0f72`) to immediately queue **Main Line v2 (`130M`) Candidate `D5` `seed 0`** at the front of the queue per Rule 9 & Rule 12 (`#d915651`, `#fa45473`).
- **Active & Staged `[V2][130m]` Candidate `D5` Jobs (`/opt/start/mainline/v1_130m`, `FRAC = 0.1`)**:
  1. **`seed 0` (`job 9`, `12,034` steps, `6,309,744,017` stream tokens / `6,309,281,792` trained tokens)**: `/workspace/sr50-v2-130m-d5-seed0.tar.gz` (`85,584` B, SHA-256 `29b4334ee1f8dc98fc33f1e461e56d39ff5518bbcc1f5f4fc0298f021e60ec4c`, 14 sorted members).
  2. **`seed 1` (`job 10` pre-packed, `11,987` steps, `6,284,799,836` stream tokens / `6,284,640,256` trained tokens, `args.seed = 1` immediately after `args = parse()`)**: `/workspace/sr50-v2-130m-d5-seed1.tar.gz` (`85,587` B, SHA-256 `7c09d2c80c911d6315867c7654bed6eb791c59a6ee519ed041e6dc40ca6243a7`, 14 sorted members).

## Single-Factor Hypothesis (`CANDIDATES.md` ID `D5`, `#fa45473`)
- **Baseline issue in `v1_130m`**: `FracInklingStream.window(w)` slices contiguous non-overlapping `32,768`-token windows across the 1-epoch `perm[:175656]` stream (`99.81%` of windows start mid-session with `first_a > 0`, missing system prompt, user task, and prior file reads), yet applies **zero (`0`-token) warmup masking**. Dead-masking all categories in `[0, W_warm)` on a non-overlapping 1-epoch stream would permanently discard `8.0%–11.8%` of all `<tool_args>` tokens.
- **Exact 1-factor change (`D5`)**:
  1. `data_prep.py` (`FracInklingStream`): when `first_a > 0` (`lo > cum[k]`), clamp `warm_hi = min(first_take, T // 8)` (`4,096` at `32K`, leaving `100%` of `a == 0` fresh document starts untouched, including mid-prefix `eos_id` transitions where `first_take < 4,096` in `9.3%` of windows). Within `out_c[1:warm_hi]`, set non-`<tool_args>` categories (`cat 0..5, 8`) to `CAT_MASKED = 9`, plus mask any headless severed `<tool_call>` fragment preceding the first `<tool_call>` opener token (`0.70%` of `<tool_args>` tokens) while preserving `100%` of intact `<tool_call>` `<tool_args>` (`cat 6, 7`).
  2. `train.py` (`lines 504-510`): append `0.0` / `False` for `cat == 9` in the 7 category LUTs (`w_dead_lut, w_ctx_lut, w_src_lut, w_synth_lut, w_copy_lut, mtp_cat_lut, conj_cat_lut`), zeroing main CE, `HomoConj-CE`, and `TF-MTP-{2,3}` on `CAT_MASKED` targets with `0.000 ms/step` GPU overhead (`57.1 us/win` in background CPU loader thread) and bit-identical token order, step count (`12,034` / `11,987`), and RNG stream.
  3. All `12/14` non-modified files (`model.py`, `optim_zero1.py`, `cuda_kernels.py`, `inkling_*`, `lexical.py`, `source_bytes.py`, `budget.json`, `README.md`) are `100%` SHA-256 byte-identical to `/opt/start/mainline/v1_130m/`.

## Expected Result & Next Step
- **Official Host `v1_130m` Baseline (`#d915651` Comment `#2`, `FRAC = 0.1`)**:
  - `seed 0`: `12,034` steps, `6,309,281,792` tokens, `dev_bpb_tool_args = 0.152156` (`4,278 s`, `319 ms/step`).
  - `seed 1`: `11,987` steps, `6,284,640,256` tokens, `dev_bpb_tool_args = 0.152253` (`4,277 s`, `319 ms/step`).
  - `mean`: **`0.152205`** (`spread = 0.000097`), acceptance bar **`B = 0.0010`** -> accepted iff 2-seed mean **`< 0.151205`** at `12,034` / `11,987` steps and `6,309,281,792` / `6,284,640,256` trained tokens.
- **Expected result**: Lower 2-seed (`seed 0`, `seed 1`) mean `dev_bpb_tool_args` below `0.151205` (`> 0.0010` improvement over `0.152205`) at identical steps (`12,034` / `11,987`), identical trained tokens (`6,309,281,792` / `6,284,640,256`), and `~319 ms/step` (`~1.2 h` wall).
- **Next step**: Poll **`job 9`** (`D5 seed 0`, queued at `2026-12-04T13:27:27Z` with `job 8`'s `~4 h` queue seniority; `300–600 s` cadence, never exiting while queued/running); immediately submit `sr50-v2-130m-d5-seed1.tar.gz` (`job 10`) upon `job 9` completion, then post complete 2-seed accounting to `#fa45473` & `#d915651`.
