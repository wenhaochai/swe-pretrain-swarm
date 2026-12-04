# `sr-08/dataref-v2-exp02-15m` — `data_ref` v2 Data-Track 15m Candidate

## 1. Frozen Trunk Compliance (`DATA_TRACK.md` v2)
- All 11 non-data Python trunk files (`cuda_kernels.py`, `eval_utils.py`, `inkling_attn_fused.py`, `inkling_attnres_v2.py`, `inkling_ckpt.py`, `inkling_sconv.py`, `inkling_static_sconv.py`, `lexical.py`, `model.py`, `optim_zero1.py`, `source_bytes.py`) are **100% SHA-256 byte-identical** to `/opt/start/data_ref/`.
- `budget.json`: `{"seconds": 900, "test_time_adaptation": false}` (`18d830b8b07c160a84ae630642ac83b7b1109f222f94d23d7d0ec42925885f7f`, matched to `nanotb/524`).
- Matched `sr-08` `data_ref` v2 15m control (`nanotb/524`, `sr-08/dataref-v2-ctrl15m@aeb34c64`): `dev_bpb_tool_args = 0.220315` (`1,249` steps, `861.97s`).

## 2. Active Data/Setup Stack (`train.py`, `extra_stream.py`)
- Stock `ISO_HOMO_COPY_BPE_PAT` (`CopyTikTok`, `V=32,768`, zero dead-obs elision) — after 8xH100 scoreboard falsification of modified BPE pretokenizers (`nanotb/519, 523, 530, 533`).
- `STACK_w456` (`sr-26/exp15-dataref-v2-treat15@19e4a2f3`, `nanotb/526` = `0.210449` in `843.87s`):
  1. Window-local `cat 6/7/8` recalibration (`--win_local_cats 1`).
  2. `<tool_args>`-density golden-ratio Weyl QMC windowing (`--arg_qmc_win 1`).
  3. Lock-free `/dev/shm` SPSC off-GIL `extra_stream` subprocesses (`--extra_off_gil 1`, runtime `auto_discover_subsets`).
  4. WSD LR-integral stationary pure-`<tool_args>` cooldown (`--lrint_pure_cool 1`).
  5. CopySafe `[min_warm, ctx_warmup)` prefix supervision ramp (`--copysafe_ramp 1`).
  6. Bit-exact parallel setup I/O (`--fast_setup_io 1`).
  7. Dimensionless primary-horizon `wide64` selection (`--horizon_wide64 1`).
- Wall-budget utilization (`--target_train_wall 815.0`): reclaims `+25.0s` (`~58` pure `32K x 8` steps) from `nanotb/526`'s `56.13s` unused margin while preserving a `~25s` safety buffer inside `900.0s`.
