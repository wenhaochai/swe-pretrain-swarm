# `[KERNEL][A11]` Part C (`sr-64`): Race-Free Warm-Compile, Hardlink Cache Seeding, `_GL_STATE` Broadcast & Upgraded Bit-Exact `data_prep.py`

Built on the frozen Rule-12 base stack (`/opt/start/mainline/v1_130m` + `gd_g1h128` from `origin/sr-53/v2-g1-hd128-w8@5e97c0e45`), changing **only** Area A11 Part C owned files (`sr64_startup_compile.py`, `data_prep.py`, and pre-`clock.init()` warmup/GC hooks in `train.py`):

1. **Two-Phase Race-Free Warm-Compile + Hardlink Seeding + `_GL_STATE` Broadcast + GPU Snapshot (`sr64_startup_compile.py`)**:
   - Pre-`import torch` `setup_jit_env()` creates `0o755` per-rank JIT dirs and enables `TORCHINDUCTOR_FX_GRAPH_CACHE=1` + `TORCHINDUCTOR_AUTOGRAD_CACHE=1`.
   - Phase 1 (`world > 1`, Rank 0 solo): compiles `opt.warmup_compiled_helpers()` + 1 collective-free trunk microbatch `fwd + bwd` without 8-rank `SubprocPool`/`ptxas` contention, broadcasts `inkling_attn_fused._GL_STATE` selections across DDP (skipping 7x redundant `_gl_check` timing sweeps on Ranks `1..7`), atomically hardlink-seeds `triton/` and `inductor/{autotune,triton}` into Ranks `1..7`'s isolated cache dirs (`0` cross-rank write contention, `0` extra tmpfs bytes), and drops follower `compile_threads` to `1` (`-224` `SubprocPool` workers).
   - Phase 2 (all ranks): runs 1 full `run_step(..., zero_lr=True)` and restores exact initial weights/buffers in-place from GPU-resident `GpuStateSnapshot` (`0` PCIe round-trip).
   - `StepTimingAndGcGuard`: freezes startup objects and disables cyclic GC during timed DDP steps to eliminate multi-rank GC straggler stalls on `max_rank(step_ms)`.
2. **Upgraded Bit-Exact `data_prep.py` (`0` byte diff vs `v1_130m` on `seed=0` & `seed=1`)**:
   - Dedicated 1-file C++ `pyarrow.input_stream` gzip workers across all 20 `.jsonl.gz` sources concurrently (`gz_workers = min(len(my_gz_list), max(3, cores_per_rank))`, eliminating `G3`'s `87.91s` sequential `[c4, b5]` bottleneck) + 2-thread `16 MiB` overlapped read queue + deferred `json.loads`/UTF-8 raw-JSON work-stealing chunks + parallel `ThreadPoolExecutor` header sampling in `discover_schema_matched_extra_gz` and `fit_copy_tokenizer`.
