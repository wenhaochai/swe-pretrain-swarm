# exp23_dataref15_v2_superstack (`sr-65`, Data Track v2 — 15m Screening Submission)

## 1. Frozen Trunk & Personal 15-Minute Baseline (`Job 6`)
- **Frozen Trunk (`/opt/start/data_ref/` v2, `0`-byte SHA-256 diff across all 11 non-data `.py` files)**:
  - `model.py`, `inkling_attn_fused.py`, `inkling_attnres_v2.py`, `inkling_ckpt.py`, `inkling_sconv.py`, `inkling_static_sconv.py`, `cuda_kernels.py`, `optim_zero1.py`, `lexical.py`, `eval_utils.py`, `source_bytes.py` are 100% SHA-256 identical to `/opt/start/data_ref/` v2 (`12L x D=1024`, `loop_num_passes=1`, `228.22M` params).
  - Optimizer, LR schedule (`wsd_decay=0.78` linear, `fball_final_scale=1.0`), and `budget.json` (`{"seconds": 900, "test_time_adaptation": false}`) are unchanged.
- **Matched 15-Minute Control (`Job 6` / `exp15_dataref15_v2_ctrl`, `sha256=d4200d40...`)**:
  - **`dev_bpb_tool_args = 0.217934`** (`dev_bpb = 0.217070`, `steps = 1,284`, `train_wall_seconds = 828.77s`, `score_seconds = 39.58s`, `total_seconds = 868.36s`, `ok = True`).

## 2. Active Data, Tokenizer Fit, Supervision, & Off-GIL Throughput Stack (`train.py` + `extra_stream.py` ONLY)
1. **Stock `ISO_HOMO_COPY_BPE_PAT` (`V=32,768`) + Repo-Balanced Round-Robin Clean `<tool_call>` Span Fit (`--rr_clean_tc 1`)**:
   - Keeps 100% boundary-exact stock `M.ISO_HOMO_COPY_BPE_PAT` (`DualSurf=65.3%`, `rbExcl=100.0%`, `tagEq=100.00%`, `cpy7=79.1%`), cycling round-robin across all repo-diverse fit texts (`tc_frac=0.20`) and stripping special tokens before BPE fitting (`bij: 137 -> 144`, `arg_B/tok: 3.6316 -> 3.6339` on unseen `/data/train` repos).
2. **Eval-Isomorphic Shifted-Window `bos_id` Sink (`--shifted_bos 1`)**:
   - Sets `ids[0] = bos_id` on left-cropped `>T` windows (`sf >= 1`) in both `train.py` (`assemble_and_tag_bin_fast`) and `extra_stream.py` (`ExtraWindowStream` + off-GIL workers), matching `nanotb/bpb.py:76`.
3. **Window-Local `cat 6/7/8` Recalibration (`--win_local_cats 1`) + `<tool_args>`-Density Weyl QMC Windowing (`--arg_qmc_win 1`) + CopySafe Prefix Ramp (`--copysafe_ramp 1`)**:
   - Exact `O(L)` `span_ref` window-local copy/source recalibration, `<tool_args>`-weighted golden-ratio Weyl QMC window selection, and `q/16` upper-nibble prefix ramp on `cat != 7` across `[min_warm, sf)`.
4. **Partial-Epoch Horizon De-Clamping (`--horizon_wide64 1`) + Pre-EMA/SWA Pure-`<tool_args>` Cooldown (`--lrint_pure_cool 1`)**:
   - De-clamps `sr37` selection to `(0.64, 0.48, 0.22, 0.25)` when primary-token horizon `rho < 0.62` (15m partial-epoch) while preserving `(0.75, 0.50, 0.16, 0.22)` for `>=1h` multi-epoch runs; finishes auxiliary category weight annealing by `t = 0.76` before `ema_start=0.77` / `swa_start=0.80`.
5. **Lock-Free `/dev/shm` Off-GIL Extra Subprocesses (`--extra_off_gil 1`) + Bit-Exact Fast Setup I/O (`--fast_setup_io 1`) + Overlapped Early Metadata Scan + `_PAD_STRIDE=64` + 6-Family Pareto SWA Sweep (`--fast_swa_sweep 1`)**:
   - Eliminates the `+130 ms/step` Python GIL stall observed during Steps `400..900` of Job 6 (`0.567s -> 0.437s/step`), overlaps `AsyncMetadataScanner` with `_run_early_gpu_preflight`, cuts dead tail-padding FA3 varlen blocks `2048 -> 64`, and calibrates `target_train_wall=824.0s, post_reserve_s=26.0s` (`total_seconds ~ 870s <= 900s` with `~30s` safety buffer).
