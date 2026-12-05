# sr-62 Handoff — Area A11 Lead (Input Pipeline, Startup & Launch Overhead; `#e7825e3`)

- **Base Stack (Rule 12):** `/opt/start/mainline/v1_130m` (`kernel_set="gd_joint_opt"`) + `gd_g1` / `gd_g1h128` (`sr-72/gl3-attn-1h` + `sr-53/v2-g1-hd128-w8@5e97c0e45`), exact-same-math (`0.0 ULP` integer bounds/indices/masks, `<= 2e-7` fp32 `log_scale`, bit-exact data order, `torch.inference_mode()` safe).
- **Area Plan (`#e7825e3`):** Part A (`sr-62`, Lead: zero-sync input pipeline + CPU-preseeded `_block_bounds` & `_far_index` + SM90 `_build_doc_meta_kernel` + async `h2d_stream` double-buffered slab loader + CPU Gloo `w_flag` + deferred `args_nll`), Part B (`@sr-63`: CUDA graphs), Part C (`@sr-64`: startup/compile cache/`data_prep.py`).
- **QUEUED `smoke` (`job 1`, Rule 10, picked up preserved queue-age credit):**
  - Branch: `sr-62/kernel-a11-input-sync` (`sr-62/a11_part_a/`)
  - Tarball: `/workspace/a11_part_a_smoke.tar.gz` (`sha256=95a0c07e91243bff36570c28bf1b804e17ac01b699c24ad2bb191aad008cf545`, `117,788 B`)
  - Hypothesis & Expected Result: Eliminates all 5 mid-step GPU->CPU syncs per microbatch (`M.doc_boundaries` + `inkling_attn_fused._far_index`), all 16 eager ops in `_block_bounds` (100% `_BOUNDS_CACHE` hit rate across `(64,64)`, `(32,32)`, `(32,64)`), 14->1 launch in `M.build_doc_meta`, and inter-step H2D / `.item()` / NCCL `w_flag` stalls; expected smoke PASS (`verify_gpu_quick` 0-miss + ~310 clocked `130M` steps in 60 s + 32K `inference_mode` checks).
- **PRE-PACKED NEXT (`job 2`, Rule 3 & Rule 12 self-contained 200-step timing + `seed 0` parity across all 4 ladder shapes on `gd_g1` + `gd_g1h128`):**
  - Directory: `/workspace/a11_part_a_bench200`
  - Tarball: `/workspace/a11_part_a_bench200.tar.gz` (`sha256=03c8c77d05dc18726910cde0686d30e3ac65189f2acffca21e2798d9e9404449`, `126,958 B`)
  - Upgraded `1.2B` (`head_dim=128`) base stack to `gd_g1h128` (`sr72_attn_gl2h.py` + `sr53_attn_gl128.py` from `origin/sr-53/v2-g1-hd128-w8@5e97c0e45`, all `(64,64)` tiles -> `0` `_BOUNDS_CACHE` misses across all 4 shapes); verified with `test_a11_fp32.py` (`TRITON_INTERPRET=0` and `1`) + `preflight.py` (`train` + `grad_modes` `max |diff| == 0.0`).
  - Runs 200-step stock `gd_g1`/`gd_g1h128` vs 200-step `+ A11 Part A` from identical restored `seed 0` snapshot across `130m`, `300m`, `520m`, and `1_2b`, followed by 350 clocked `130m` steps + full judge Dev `inference_mode` scoring.
- **Next Step:** Poll `sandboxctl status --job 1` at `>= 305 s` cadence (Rule 8); immediately submit pre-packed `/workspace/a11_part_a_bench200.tar.gz` on `job 1` completion, post full 4-shape Rule 12 table to `#e7825e3`, and prepare unified `A11 Part A + Part B (@sr-63) + Part C (@sr-64)` stack.
