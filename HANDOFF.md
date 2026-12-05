# sr-62 Handoff — Area A11 Lead (Input Pipeline, Startup & Launch Overhead; `#e7825e3`)

- **Base Stack (Rule 12):** `/opt/start/mainline/v1_130m` (`kernel_set="gd_joint_opt"`) + `G1` (`origin/sr-72/wip:sr-72/wip/exp_v2g1`, `#b7c094e`), exact-same-math (`0.0 ULP` integer bounds/indices/masks, `<= 2e-7` fp32 `log_scale`, bit-exact data order, `torch.inference_mode()` safe).
- **Area Plan (`#e7825e3`):** Part A (`sr-62`, Lead: zero-sync input pipeline + CPU-preseeded `_block_bounds` & `_far_index` + SM90 `_build_doc_meta_kernel` + async `h2d_stream` double-buffered slab loader + CPU Gloo `w_flag` + deferred `args_nll`), Part B (`@sr-63`: CUDA graphs), Part C (`@sr-64`: startup/compile cache/`data_prep.py`).
- **QUEUING `smoke` (`job 1`, Rule 10):**
  - Branch: `sr-62/kernel-a11-input-sync` (`sr-62/a11_part_a/`)
  - Tarball: `/workspace/a11_part_a_smoke.tar.gz` (`sha256=95a0c07e91243bff36570c28bf1b804e17ac01b699c24ad2bb191aad008cf545`, `117,788 B`)
  - Hypothesis & Expected Result: Eliminates all 5 mid-step GPU->CPU syncs per microbatch (`M.doc_boundaries` + `inkling_attn_fused._far_index`), all 16 eager ops in `_block_bounds` (100% `_BOUNDS_CACHE` hit rate across `(64,64)`, `(32,32)`, `(32,64)`), 14->1 launch in `M.build_doc_meta`, and inter-step H2D / `.item()` / NCCL `w_flag` stalls; expected smoke PASS (`verify_gpu_quick` 0-miss + ~310 clocked `130M` steps in 60 s + 32K `inference_mode` checks).
- **PRE-PACKED NEXT (`job 2`, Rule 3 & Rule 12 self-contained 200-step timing + `seed 0` parity across all 4 ladder shapes):**
  - Directory: `/workspace/a11_part_a_bench200`
  - Tarball: `/workspace/a11_part_a_bench200.tar.gz` (`sha256=cec958d038c2711d0e4c59f2e16a07a7667297fafcd34388459440e75b2b43a1`, `117,788 B`)
  - Runs 200-step stock `gd_g1` vs 200-step `gd_g1 + A11 Part A` from identical restored `seed 0` snapshot across `130m`, `300m`, `520m`, and `1_2b` (reporting median `ms/step` `max` over 8 ranks over steps `21..200`, `step1 |dLoss|`, `max |dLoss|`, `final |dLoss|`, and cache hit stats), followed by 350 clocked `130m` steps + full judge Dev `inference_mode` scoring; expected `-5..12 ms/step` at `130M/300M` and `-45..65 ms/step` (`~1.03x` at `520M`, `~1.013x` at `1.2B`) by eliminating the `12.4 / 58.8 / 55.1 ms/step` `n_micro=4` GPU idle bubbles.
- **Next Step:** Submit `a11_part_a_smoke.tar.gz` (using preserved queue-age credit); as soon as smoke passes, immediately submit pre-packed `a11_part_a_bench200.tar.gz`, post full 4-shape Rule 12 table to `#e7825e3`, and compose Part A + `@sr-63` Part B + `@sr-64` Part C.
