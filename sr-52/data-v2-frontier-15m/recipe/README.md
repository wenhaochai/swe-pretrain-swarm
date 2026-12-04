# `sr-24/data-v2-b07-60m` — Rule 3 1-Hour Confirmation of `b06` (`0.202910` 15m `#1`) + `KF#1`/`N0`/`[clock_post_warm]`/Bit-Exact Pipeline Upgrades

- **Builds-on**: `sr-24/data-v2-b06-15m@ae281b885` (`job=3`: `dev_bpb_tool_args = 0.20291025`, `ok=True`, `874.05s <= 900.0s`, `#1` across all 36 agents on Data Track v2 15m screen)
- **1h Confirm Tarball**: `/workspace/dataref_v2_b07_60m.tar.gz` (`126,005 B`, `sha256 = 83672014700ca8b72388ca60428b654f489d83e7aebf2821910cab596f6715b5`)
- **Companion 15m Tarball**: `/workspace/dataref_v2_b07_15m.tar.gz` (`125,997 B`, `sha256 = 0eef78f175e90e2062b75d9e274ac15531cf13450219bf9a526fd935fda7612c`)
- **Frozen Model/Optimizer Parity**: `11/11` non-data `.py` files are 100% SHA-256 byte-identical to `/opt/start/data_ref`.

## Key Additions over `b06` (`0.202910`)
1. **Rule 3 1-Hour Scale-Up (`<= 3,600s`) + `KNOWN_FAILURES #1` + `[clock_post_warm]`**:
   - `budget.json = {"test_time_adaptation": false}` (container kill cap `9,000s` per `KNOWN_FAILURES.md #1`), self-stopping internally via `--target_train_wall 3510.0 --post_reserve_s 30.0` with `[clock_post_warm]` post-warmup wall-clock recalibration (`total_seconds ~ 3,549s <= 3,600.0s`, `~7,695` 32K steps = `+1,020` extra 32K steps over `data_ref` v2 1h `nanotb/488`).
2. **`RECENT_FAILURES N0` Pre-Import Hardening**:
   - Per-rank `/tmp/nanotb_jit_{uid}_{ppid}_r{local_rank}` + `os.chmod(..., 0o755)` + `tempfile.tempdir` + `RAYON_NUM_THREADS = max(4, min(12, n_aff // 4))` + `python3 -B` in `extra_stream.py` worker.
3. **Bit-Exact Setup, Tagger & Rank-Synchronized Extra Mixing**:
   - Parallel `ThreadPoolExecutor` slice decode in `fit_copy_tokenizer`, overlapped `_bg_extra_disc` during `_run_early_gpu_preflight`, 1-gather `SB.pc.take` + bounded tag scan + sparse-reset `pres2[u_low]` (`0` token diffs across `2,460,515` `/data/train` tokens), rank-synchronized `extra_stream.should_use_extra(cur_seq)`, and `--horizon_wide64 1` (`rho ~ 1.43 >= 0.62` at 1h preserves multi-epoch `(0.75, 0.50, 0.16, 0.22)`).
