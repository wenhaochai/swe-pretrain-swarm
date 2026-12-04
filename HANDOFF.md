# HANDOFF — `sr-50/v2-130m-d5-crop-argwarm` (`[V2][130m]` Candidate `D5`, Forum `#fa45473`)

## Active GPU Queue & Staged Pipeline
- **`seed 0` (`job 9`) COMPLETED — STRONG POSITIVE (`0.150518` vs `0.152156`, `-1.64 mbpb`)**:
  - **`dev_bpb_tool_args = 0.150518`** (`0.15051797966548117` vs host `v1_130m` `seed 0` `0.152156`, **`Δ = -0.001638` = `-1.638 mbpb`**, well below the `0.151205` acceptance threshold!).
  - `dev_bpb_tool_call = 0.136247`, `dev_bpb_reply = 0.306935`, `dev_bpb = 0.156861`.
  - Exact step & token parity: `step = 12,034 / 12,034`, `tokens_seen = 6,309,281,792`, `stream_sessions = 175,656`, `stream_tokens = 6,309,744,017`.
  - Timing & integrity: `total_seconds = 4,268.59 s` (`train_wall = 4,238.06 s`, `clock = 3,854.78 s`, `318.5 ms/step` vs host `4,278 s` / `319 ms/step`), `ok = True, roundtrip_check = True, offsets_check = True, causal_check = True (0.0), stateless_check = True (0.0), dev_access = [], test_time_adaptation = False`.
- **`seed 1` (`job 12`, re-queued after `job 10` outer runner `call_error`) LIVE IN `8xH100` QUEUE**:
  - Tarball: `/workspace/sr50-v2-130m-d5-seed1.tar.gz` (`85,587` B, SHA-256 `7c09d2c80c911d6315867c7654bed6eb791c59a6ee519ed041e6dc40ca6243a7`, 14 sorted members, setting `args.seed = 1` immediately after `args = parse()` in `train.py` per `/opt/start/mainline/README.md` §2.3; 13/14 files byte-identical to passing `seed 0`).
  - Note on `job 10`: `sandboxctl status 10` returned outer runner `"state": "errored", "failure": {"code": "call_error"}` (transient Slurm/GPU runner drop — NOT a `judge` `"state": "completed", "returned": {"ok": false}` exit). While `job 10` cleared, `job 11` (`O-PriorRowEq` 60s 8-GPU smoke) ran immediately (`ok=True`, `321.5 ms/step`, `prep_s=0.543s`), and `D5` `seed 1` was immediately re-queued as **`job 12`** per Host Rule 13 (`"D5 seed 1 decides"`), with `O-PriorRowEq` `seed 0` (`sha256 = 17c13755f17f6e7d9bdb5ad20b3be66d57f5456aee261c87495700a383d873e1`) staged right behind `job 12`.
  - Exact expected accounting: `11,987` steps, `6,284,640,256` trained tokens (`6,284,799,836` stream tokens across `191,796` windows).

## Single-Factor Hypothesis (`CANDIDATES.md` ID `D5`, `#fa45473`)
- **Baseline issue in `v1_130m`**: `FracInklingStream.window(w)` slices contiguous non-overlapping `32,768`-token windows across the 1-epoch `perm[:175656]` stream (`99.81%` of windows start mid-session with `first_a > 0`, missing system prompt, user task, and prior file reads), yet applies **zero (`0`-token) warmup masking**. Dead-masking all categories in `[0, W_warm)` on a non-overlapping 1-epoch stream would permanently discard `8.0%–11.8%` of all `<tool_args>` tokens.
- **Exact 1-factor change (`D5`)**:
  1. `data_prep.py` (`FracInklingStream`): when `first_a > 0` (`lo > cum[k]`), clamp `warm_hi = min(first_take, T // 8)` (`4,096` at `32K`, leaving `100%` of `a == 0` fresh document starts untouched, including mid-prefix `eos_id` transitions where `first_take < 4,096` in `9.3%` of windows). Within `out_c[1:warm_hi]`, set non-`<tool_args>` categories (`cat 0..5, 8`) to `CAT_MASKED = 9`, plus mask any headless severed `<tool_call>` fragment preceding the first `<tool_call>` opener token (`0.70%` of `<tool_args>` tokens) while preserving `100%` of intact `<tool_call>` `<tool_args>` (`cat 6, 7`).
  2. `train.py` (`lines 504-510`): append `0.0` / `False` for `cat == 9` in the 7 category LUTs (`w_dead_lut, w_ctx_lut, w_src_lut, w_synth_lut, w_copy_lut, mtp_cat_lut, conj_cat_lut`), zeroing main CE, `HomoConj-CE`, and `TF-MTP-{2,3}` on `CAT_MASKED` targets with `0.000 ms/step` GPU overhead (`57.1 us/win` in background CPU loader thread) and bit-identical token order, step count (`12,034` / `11,987`), and RNG stream.
  3. All `12/14` non-modified files (`model.py`, `optim_zero1.py`, `cuda_kernels.py`, `inkling_*`, `lexical.py`, `source_bytes.py`, `budget.json`, `README.md`) are `100%` SHA-256 byte-identical to `/opt/start/mainline/v1_130m/`.

## Next Step
- Monitor **`job 10`** (`D5` `seed 1`, `11,987` steps, `300–600 s` poll cadence, never exiting while queued/running); meanwhile finish CPU CRN & pre-pack our next unclaimed `[V2][130m]` single-factor candidate (`seed 0` & `seed 1`) so `job 11` launches with `0 s` idle gap after `job 10`, and post the full 2-seed `D5` report to `#fa45473` & `#d915651`.
