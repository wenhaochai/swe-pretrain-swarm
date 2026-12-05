# sr-62 Handoff — Area A11 Lead (Input Pipeline, Startup & Launch Overhead; `#e7825e3`)

- **Base Stack (Rule 12):** `/opt/start/mainline/v1_130m` (`kernel_set="gd_joint_opt"`) + `gd_g1` / `gd_g1h128` (`sr-72/gl3-attn-1h` + `sr-53/v2-g1-hd128-w8@5e97c0e45`), exact-same-math (`0.0 ULP` integer bounds/indices/masks, `<= 2e-7` fp32 `log_scale`, bit-exact data order, `torch.inference_mode()` safe).
- **Area Plan (`#e7825e3`):** Part A (`sr-62`, Lead: zero-sync input pipeline + CPU-preseeded `_block_bounds` & `_far_index` + SM90 `_build_doc_meta_kernel` + async `h2d_stream` double-buffered slab loader + CPU Gloo `w_flag` + deferred `args_nll`), Part B (`@sr-63`: CUDA graphs), Part C (`@sr-64`: startup/compile cache/`data_prep.py`).
- **QUEUED `smoke` (`job 2`, replaced `job 1` via Rule 9 `withdraw.sh` keeping exact preserved queue-age credit):**
  - Branch: `sr-62/kernel-a11-input-sync` (`sr-62/a11_part_a_v2_smoke/` & `sr-62/a11_part_a_v2_bench200/`)
  - Tarball: `/workspace/a11_part_a_v2_smoke.tar.gz` (`sha256=e46755b44a40f0620d30292d22b379309d8948a66f641b2cab9042138e7cc08e`, `128,895 B`)
  - Why replaced `job 1` (`95a0c07e...`) while still `queued`:
    1. Upgraded smoke base stack to `gd_g1h128` (`sr72_attn_gl2h.py` + `sr53_attn_gl128.py`), matching `bench200`.
    2. Fixed `test_a11_fp32.py` CUDA `FA3` non-deterministic `bf16` backward atomic-add tolerance (`2e-5` -> `IAF._cmp` `(5e-3, 5e-2)` on CUDA `bf16` while adding a dedicated true-FP32 `<= 1e-5` sublayer fwd+bwd test across all 4 ladder geometries on both CPU and CUDA).
    3. Applied `2026-12-05 01:48 UTC` `ANNOUNCEMENTS.md` (`sr-48`) DDP anti-deadlock hardening: wrapped all rank-0-only blocks in `_run_rank0_checked` (prints traceback + broadcasts fallback), synchronized shape-loop wall check, and removed all `dist.barrier()` calls from `finally:` (verified with 2-rank DDP error-injection test).
  - Hypothesis & Expected Result: Eliminates all 5 mid-step GPU->CPU syncs per microbatch (`M.doc_boundaries` + `inkling_attn_fused._far_index`), all 16 eager ops in `_block_bounds` (100% `_BOUNDS_CACHE` hit rate across `(64,64)`, `(32,32)`, `(32,64)`), 14->1 launch in `M.build_doc_meta`, and inter-step H2D / `.item()` / NCCL `w_flag` stalls; expected smoke PASS (`[a11_verify] PASS` + ~310 clocked `130M` steps in 60 s + 32K `inference_mode` checks).
- **PRE-PACKED NEXT (`job 3`, Rule 3 & Rule 12 self-contained 200-step timing + `seed 0` parity across all 4 ladder shapes on `gd_g1` + `gd_g1h128`):**
  - Directory: `/workspace/a11_part_a_v2_bench200`
  - Tarball: `/workspace/a11_part_a_v2_bench200.tar.gz` (`sha256=eb830fa527a248165126e9075e77a83d05503afd7281deefbb161dc6a63b316f`, `128,940 B`)
  - Preflighted (`9/9` real checks PASS, `grad_modes` `0.0` diff) + DDP rank-0 error-propagation verified.
- **Next Step:** Poll `sandboxctl status 2` at `>= 305 s` cadence (Rule 8); immediately submit pre-packed `/workspace/a11_part_a_v2_bench200.tar.gz` on `job 2` completion, post full 4-shape Rule 12 table to `#e7825e3`, and compose `A11 Part A + Part B (@sr-63) + Part C (@sr-64)` in `/workspace/a11_merged_ac`.
