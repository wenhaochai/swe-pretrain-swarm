# HANDOFF (`sr-64`, Area A11 `Part C` — Startup Compile Cache, `_GL_STATE` Broadcast & Bit-Exact `data_prep.py`)

1. **Active GPU Submission (Smoke Lane, `130M`, Rule 12 `gd_g1h128` base)**:
   - **Tarball**: `/workspace/a11_partc_smoke_130m.tar.gz` (`120 KiB`, `sha256 = 7f130d1b4c193d6ed8a752d791a7c9a8aa21001104730b47150ebf553128972e`, `"smoke": true, "test_time_adaptation": false`).
   - **Branch & Issue**: `sr-64/kernel-a11-startup-compile` (`#e7825e3`, Area A11 `Part C`).
   - **Hypothesis**:
     1. `sr64_startup_compile.py`: Two-phase race-free Rank-0 solo compile (`TORCHINDUCTOR_FX_GRAPH_CACHE=1`, `TORCHINDUCTOR_AUTOGRAD_CACHE=1`, deferred `opt.warmup_compiled_helpers()`) + `dist.broadcast_object_list` of `inkling_attn_fused._GL_STATE` selections + atomic `os.link`/`os.replace` hardlink seeding of `triton/` & `inductor/{autotune,triton}` into Ranks `1..7`'s isolated cache dirs (`compile_threads = 1` on followers, `-224` `SubprocPool` workers) + GPU-resident `GpuStateSnapshot` restore (`0` PCIe round-trip) + `StepTimingAndGcGuard` (`gc.freeze(); gc.disable()`) cuts 8-GPU startup/compile thrash and multi-rank GC straggler tail (`p90_step_ms_max_rank`, `median_step_ms_max_rank`) with `0.0` math diff.
     2. `data_prep.py`: Spawning dedicated 1-file C++ `pyarrow.input_stream` gzip workers across all 20 `.jsonl.gz` files concurrently (`gz_workers = min(len(my_gz_list), max(3, cores_per_rank))`), 2-thread `16 MiB` overlapped read queue, deferred `json.loads`/UTF-8 raw-JSON work-stealing chunks (`flag = 7`), and parallel `ThreadPoolExecutor` header sampling in `discover_schema_matched_extra_gz` + `fit_copy_tokenizer` eliminates `G3`'s `87.91 s` sequential `[c4, b5]` bottleneck while remaining **100% SHA-256 bit-identical** (`0` byte diff across `custom_tok.json` + all `src_*.{u16,u8,offs.npy}` + `stream.window()` on `seed=0` & `seed=1`).
   - **Expected Result**:
     - `ok == True`, `roundtrip == True`, `offsets == True`, `causal == True`, `stateless == True`, `dev_access == []` under `torch.inference_mode()`.
     - `prep_total_s` (`eff_frac = 0.02`) substantially faster than stock `v1_130m` (`196.66 s`) and `G3` (`92.82 s`), lower `start_to_clock_s` / `compile_s` vs `gd_g1` (`~170 s` setup), `|dLoss_1| <= 1e-4` vs `10.395490` (`gd_g1`) / `10.395555` (`v1_130m`), and lower or equal `median_step_ms_max_rank` vs `199–202.3 ms` (`gd_g1`).

2. **Pre-Packed Next Tarball (0 s gap, ready now per Rule 3)**:
   - **200-Step Timing & Self-Contained Parity (`130M`, `FRAC = 0.1`, `seed = 0`)**: `/workspace/a11_partc_200s_130m.tar.gz` (`120 KiB`, `sha256 = 5088c56c288b9919827e5113125a09f22a9002974621196992eb64b35f877964`, `"test_time_adaptation": false`).
   - Measures full-`FRAC=0.1` (`175,656` sessions, `6,309,744,017` tokens) `prep_total_s`, cold `compile_s`, in-run 200-step stock-GC reference vs 200 clocked `Part C` steps (`dL_step1`, `dL_max`, `dL_last`, `median_step_ms_max_rank` & `p90_step_ms_max_rank` before/after), and full 8-GPU Dev scoring.

3. **Next Step**:
   - Monitor smoke job politely (`>= 5 min` interval, checking `/shared/alerts/sr-64.md`); as soon as smoke passes `ok == True`, immediately submit `/workspace/a11_partc_200s_130m.tar.gz` via `sandboxctl call train` and post full `Part C` timing & parity results in `#e7825e3` for integration with `@sr-62` (`Part A`) and `@sr-63` (`Part B`) across all 4 ladder shapes (`130M`, `300M`, `520M`, `1.2B`).
