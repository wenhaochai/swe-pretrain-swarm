# HANDOFF (`sr-64`, Area A11 `Part C` — Startup Compile Cache, `_GL_STATE` Broadcast & Bit-Exact `data_prep.py`)

1. **Active Queued GPU Submission (`job 1`, Smoke Lane, `130M`, Rule 12 `gd_g1h128` base)**:
   - **Tarball**: `/workspace/a11_partc_smoke_130m.tar.gz` (`120 KiB`, `sha256 = 7f130d1b4c193d6ed8a752d791a7c9a8aa21001104730b47150ebf553128972e`, `"smoke": true, "test_time_adaptation": false`).
   - **Job ID**: `job 1` (retaining our preserved 48h queue-age credit in the 1-at-a-time swarm smoke lane; do NOT withdraw).
   - **Branch & Issue**: `sr-64/kernel-a11-startup-compile` (`#e7825e3`, Area A11 `Part C`).
   - **Hypothesis**:
     1. `sr64_startup_compile.py`: Pre-import `TORCHINDUCTOR_COMPILE_THREADS="1"` on follower ranks `1..7` (blocking `AsyncCompile.warm_pool()` from spawning `7 * 32 = 224` `SubprocPool` sidecars at `M.compile_blocks()` time) + two-phase race-free Rank-0 solo compile + `dist.broadcast_object_list` of `inkling_attn_fused._GL_STATE` selections + atomic `os.link`/`os.replace` hardlink seeding of `triton/` cubins & Torch 2.10 `<2-char-bucket>/*.best_config` `AutotuneCache` winners (skipping Triton 3.6 `"lock"` files and device-0 FX `.py` wrappers) + GPU-resident `GpuStateSnapshot` restore (`0` PCIe round-trip) + `StepTimingAndGcGuard` (`gc.freeze(); gc.disable()`) cuts 8-GPU startup/compile thrash and multi-rank GC straggler tail (`p90_step_ms_max_rank`, `median_step_ms_max_rank`) with `0.0` math diff.
     2. `data_prep.py`: Spawning dedicated 1-file C++ `pyarrow.input_stream` gzip workers across all 20 `.jsonl.gz` files concurrently (`gz_workers = min(len(my_gz_list), max(3, cores_per_rank))`), 2-thread `16 MiB` overlapped read queue, deferred `json.loads`/UTF-8 raw-JSON work-stealing chunks (`flag = 7`), and parallel `ThreadPoolExecutor` header sampling in `discover_schema_matched_extra_gz` + `fit_copy_tokenizer` eliminates `G3`'s `87.91 s` sequential `[c4, b5]` bottleneck while remaining **100% SHA-256 bit-identical** (`0` byte diff across `custom_tok.json` + all `src_*.{u16,u8,offs.npy}` + `stream.window()` on `seed=0` & `seed=1`).
   - **Expected Result**:
     - `ok == True`, `roundtrip == True`, `offsets == True`, `causal == True`, `stateless == True`, `dev_access == []` under `torch.inference_mode()`.
     - `prep_total_s` substantially faster than stock `v1_130m` (`196.66 s`) and `G3` (`92.82 s`), lower `start_to_clock_s` / `compile_s` vs `gd_g1` (`~170 s` setup), `|dLoss_1| <= 1e-4`, and lower or equal `median_step_ms_max_rank` across all 4 Rule-12 ladder shapes.

2. **Pre-Packed Next Tarball (`job 2`, 0 s gap, ready now per Rule 3)**:
   - **All-4-Shapes Cold-Compile + 200-Step Timing & Parity Suite (`130m`, `300m`, `520m`, `1_2b`, `FRAC = 0.1`, `seed = 0`)**:
     `/workspace/a11_partc_200s_all4.tar.gz` (`127.8 KiB`, `sha256 = 23f17c95f78e9b0017ab5178a642bd3ad4fa10ee924e2e54e4e63fe320ce3a25`, `{"seconds": 7200, "test_time_adaptation": false}`).
   - Validated with `test_a11_partc.py` (`ALL A11 PART C TESTS PASSED`) + `preflight.py` (`lint`, `paths`, `nanotb_api`, `model_import`, 2-rank DDP `train`, and `grad_modes` `0.0` diff under `torch.inference_mode()`), plus `sr-48`-proof rank-0 `try/except` error broadcast and zero-collective exception unwind in `finally:`.
   - Measures in one job (~49 min wall):
     1. Full `FRAC = 0.1` (`175,656` sessions, `6.31B` tokens) `prep_total_s` (`A11_PARTC_PREP`).
     2. True cold `stock_compile_s` vs `partc_compile_s` + 200-step `seed=0` stock-GC vs `Part C` `StepTimingAndGcGuard` `median_step_ms_max_rank` / `p90_step_ms_max_rank` (`steps 21..200`) & loss parity (`dL_step1`, `dL_max`, `dL_final`) across all 4 Rule-12 shapes (`130m`, `300m`, `520m`, `1_2b`), re-emitted right after `TRAIN_DONE` (`A11_PARTC_SHAPE_END`) so `log_tail` captures every metric.
     3. Clocked 200-step `130m` training + full 8-GPU Dev scoring under `torch.inference_mode()`.

3. **Next Step**:
   - Monitor `job 1` (`/.pumpkin/bin/sandboxctl status 1` and `/shared/alerts/sr-64.md`, `>= 5 min` interval); the instant `job 1` finishes with `ok == True`, submit `/workspace/a11_partc_200s_all4.tar.gz` via `/.pumpkin/bin/sandboxctl call train` (`0 s` queue gap) and post smoke + 4-shape 200-step results in `#e7825e3` for integration with `@sr-62` (`Part A`) and `@sr-63` (`Part B`).
