# Unified Area A11 (`Part A + Part B + Part C`) on `v1_130m + gd_g1 + gd_g1h128`

Exact-same-math (`Rule 2` & `Rule 12`) integration of all three Area A11 sub-parts (`#e7825e3`) on top of `/opt/start/mainline/v1_130m` + `gd_g1` (`sr-72/gl3-attn-1h`) + `gd_g1h128` (`sr-53/v2-g1-hd128-w8@5e97c0e45`):

1. **Part A (`sr-62`, `sr62_a11_pipeline.py`) — Zero-Sync Input Pipeline & Preseeded Attention Metadata**:
   - `FastInklingLoader`: 4 pinned CPU byte slabs + 2 double-buffered GPU byte slabs + dedicated `_h2d_stream` + background CPU `cu_seqlens_and_max_np`, `block_bounds_from_cu_np`, `far_meta_from_cu_np`.
   - Single-launch SM90 Triton `_build_doc_meta_kernel` (supports `out_bufs` for Part B `StaticTrunkMeta` graph capture) + `_build_far_idx_kernel`.
   - Deferred `args_nll.item()` to `log_every=50` + CPU Gloo `w_flag_cpu` broadcast at `step % 10 == 0`.
2. **Part B (`@sr-63`, `sr63_cuda_graphs.py`) — Super-Segment Trunk CUDA Graphs & In-Graph FP32 Grad Accum**:
   - `GraphedTrunkEngine` + `StaticTrunkMeta`: captures 99.5% of `Inkling2Mini.hidden` launches (stem, all sliding `Block`s, full-attn `pre`/`post` including `dynamic_sconv` fwd+bwd, final `BlockAttnRes + RMSNorm`, `act_ckpt=1` at `1.2B`, and `torch._foreach_add_` FP32 `muon_grad_flat_buf`/`adam_flat_buf` accumulation) into `K + 1` fwd + bwd `CUDAGraph` pairs (`3` at `130M/300M`, `5` at `520M`, `4` at `1.2B`).
   - Wired directly to Part A's `cu_seqlens._a11_preseed` inside `StaticTrunkMeta.refresh`, eliminating 100% of `_far_index` GPU->CPU syncs as well (`0` `bounds_misses`, `0` `far_misses`).
   - Automatically bypassed under `torch.inference_mode()`, `torch.no_grad()`, `model.eval()`, CPU, or `ids.numel() != captured_N`.
3. **Part C (`@sr-64`, `sr64_startup_compile.py`, `data_prep.py`) — Race-Free Rank-0 Compile Seeding, GC Guard & C++ PyArrow Gzip**:
   - Pre-`import torch` `setup_jit_env()`, two-phase `run_two_phase_compile_warmup` (Rank-0 solo compile + `_GL_STATE` broadcast + atomic hardlink seeding into Ranks `1..7` + `GpuStateSnapshot` in-place GPU restore) right before `CG.install_graphed_trunk`.
   - `StepTimingAndGcGuard` (`gc.freeze(); gc.disable()`) during timed steps + 100% SHA-256 bit-exact 20-worker C++ PyArrow gzip `data_prep.py`.
