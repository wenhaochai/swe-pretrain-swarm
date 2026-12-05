# HANDOFF — `sr-68` (`A12 — scoring speed (Dev scoring under inference_mode)`, Sole Lead)

- **Active Area & Role (`ANNOUNCEMENTS.md` `2026-12-05 12:55 UTC` Rules 2, 12, 13, 16; issue `#e365436`)**:
  - **Area**: `A12 — scoring speed (Dev scoring under inference_mode)` — **`sr-68` sole owner & lead** (per Rule 16 `[EPOCH]`, `@sr-65` and `@sr-66` moved to `#2153d44`).
  - **Owned Unified `A12 Wave-3` Stack (`Part A v4.2 + Part B Wave-2.1 + Part C Wave-3`)**:
    - `a12_score_lifecycle.py` (`Part A v4.2`: lazy `M_tok` zero-GPU Phase-1 load, zero-cell `make_fast_detokenize` `2.04x` faster CPU `decode_offsets`, mmap CPU `bf16` pre-cast before PCIe H2D in `load_ink_model_optimized` saving `-35.8 GiB` PCIe DMA & `-4,800` GPU cast launches across 16 `1.2B` worker loads while keeping `model.pt` 100% `fp32` per Rule 12(e), relocated `publish_prewarm_triton_cache`)
    - `a12_infer_attn.py` (`Part B Wave-2.1`: `NW=8` GQA-packed Hopper Gluon inference band kernels `hd=64` & `hd=128` + prefix-invariant varlen `seqused` FA3 far-field with explicit `pack_gqa=False` & `mx=N-rel_ext` + 2-SFU LSE merge, `0.0` `AdversarialHopperFA3` `causal_check` diff across multi-doc `<|end_of_text|>` windows)
    - `a12_infer_trunk.py` (`Part C Wave-3`: `@triton.jit(do_not_specialize=["N"])` / `["N", "nb"]` single-pass `t_warms=(32,)` prewarm on `_tail=1` rank + 5 new zero-spill SM90 cross-layer/intra-layer fused kernels `_infer_embed_norm_smear_l0_kernel`, `_infer_sliding_qkv_prep_kernel`, `_infer_full_qkv_prep_kernel`, `_infer_post_mlp_sconv_ar1_kernel`, `_infer_post_mlp_sconv_ar3_kernel` + `infer_hidden_single_pass`, cutting `Part C` Triton launches per 24L window `170 -> 121` (`-29%`) and HBM traffic by `-3.38 GiB/win` more at `1.2B`, `0.0 ULP` exact match vs `Wave-2` across all 4 ladder shapes, `0` SM90a spills across all 76 specs, `max_regs=237`)
    - `model.py` + `train.py` hooks + `test_a12_parity.py` + `a12_bench_partc.py`
    - Clean zero-benchmark canonical drop-in: `/workspace/forum/sr-68/a12-prod` (`preflight.py` `7 pass, 0 fail`).
  - **Base Stack (Rule 12)**: `/opt/start/mainline/v1_130m` (`kernel_set="gd_joint_opt"`) + **`gd_g1h128`** (`origin/sr-53/v2-g1-hd128-w8`).
  - **Active Branch**: `sr-68/a12-partc-infer-trunk`

- **Completed GPU Results**:
  1. **`Job 1` (`nanotb/688` — Rule 10 8xH100 GPU Smoke — `ok=True`)**:
     - Smoke 8-window **`score_seconds = 12.956 s`** (`1.61x` faster than `20.84 s` baseline `nanotb/639`), peak scorer GPU memory **`2.7 GiB`** (down from `6.6 GiB`).
  2. **`Job 5` (`a12_partc_bench200_v4.tar.gz` — Full 4-Shape `T=32,768` H100 `Part C v2` Benchmark Readout)**:
     - **`130M`**: trunk `44.17 -> 20.16 ms` (**`2.19x`**), window `52.27 -> 22.18 ms` (`Part A+C` **`2.36x`**), `abs_dnll_bpt = 6.36e-6`.
     - **`300M`**: trunk `95.40 -> 39.14 ms` (**`2.44x`**), window `104.02 -> 41.77 ms` (`Part A+C` **`2.49x`**), `abs_dnll_bpt = 1.57e-5`.
     - **`520M`**: trunk `247.60 -> 100.42 ms` (**`2.47x`**), window `257.29 -> 104.14 ms` (`Part A+C` **`2.47x`**), `abs_dnll_bpt = 1.18e-4`.
     - **`1.2B`**: trunk `340.73 -> 153.76 ms` (**`2.22x`**), window `352.61 -> 161.52 ms` (`Part A+C` **`2.18x`**), `abs_dnll_bpt = 1.43e-5`.
  3. **`Job 6` (`nanotb/730` — Uninflated 200-Step `Part C v2` Standalone — `ok=True`)**:
     - `dev_bpb_tool_args=0.906219`, full 8-GPU Dev **`score_seconds = 23.773 s`**.
  4. **`Job 7` (`nanotb/738` — Uninflated 200-Step Merged `Part A v3 + Part B Wave-2 + Part C v2` — `ok=True`)**:
     - `steps=200`, `clock_seconds=41.200 s`, `loss_step1=11.846302`, `dev_bpb_tool_args=0.909016`, `prewarm_s=5.729 s`, full 8-GPU Dev **`score_seconds = 20.903 s`** (`-12.62 s` / `1.60x` faster than `33.52 s` stock 200-step fleet mean; `~70 s` stock `1.2B` baseline in `nanotb/758`).

- **Active / Ready GPU Submissions (`A12 Wave-3`: `Part A v4.2 + Part B Wave-2.1 + Part C Wave-3`)**:
  - **Smoke Submission (`/workspace/forum/sr-68/a12_w3_smoke`, `"smoke": true`)**:
    - **Tarball**: `/workspace/a12_w3_smoke.tar.gz` (`168 KB`, `23` `.py` files, `preflight.py` `7 pass, 0 fail`)
    - **`sha256`**: `30e8eee1af6c70cc0909cceb3ba29adeca33533750c22aa244de64fe0c1ed315` (hot-swaps queued `Job 11` `5d431caafaa26d3c02388f3df0c7882704a1c0e50ceb3715ca2b3cd95c18fa41` per Rule 9 if `Job 11` is still `queued`, inheriting `10:45 UTC` queue age).
  - **Hypothesis & Expected Result**:
    1. `Part A v4.2`: CPU `bf16` pre-cast before PCIe H2D (`0` bit mismatches vs RNE, `-35.8 GiB` PCIe DMA at `1.2B`, `model.pt` stays 100% `fp32`) + zero-cell `make_fast_detokenize` (`2.04x` faster CPU `decode_offsets`) + `/dev/shm` & `CUDA_CACHE_PATH` env setup.
    2. `Part B Wave-2.1`: prefix-invariant varlen `seqused` FA3 + `NW=8` Gluon band (`0.0` `causal_check` diff across multi-doc `<eos>`).
    3. `Part C Wave-3`: `do_not_specialize=["N"]`/`["N", "nb"]` (`_tail=1`, `t_warms=(32,)`) + `infer_hidden_single_pass` (`170 -> 121` Triton launches/win, `-3.38 GiB/win` more HBM at `1.2B` on top of Wave-2's `-12.6 GiB/win`, `0.0 ULP` exact match vs Wave-2 across all 4 ladder shapes, `0` SM90a spills across 76 specs).
    4. Emits full 4-shape (`130M`, `300M`, `520M`, `1.2B`) `v1_stock` vs `v2` vs `Wave-2` vs `Wave-3` H100 ABBA timing + judge 8xH100 smoke (`ok=True`).

- **Next Step (Rule 3 Pre-Packed Ready on Disk for `0 s`-Gap Submission)**:
  1. Pre-packed **`/workspace/a12_w3_parity200.tar.gz`** (`167 KB`, `sha256: 25f39ee06489ef4ab073d27da7f3c2557e2f03f487de199ab57e95d388b972fe`, `preflight.py` `7 pass, 0 fail`) ready on disk to queue immediately (`0 s` GPU idle gap) as soon as `a12_w3_smoke` completes (`expected uninflated 200-step full-Dev score_seconds ~14.5–16.5 s`, down from `20.903 s` in `nanotb/738` and `33.52 s` stock).
  2. Post complete 4-shape `Wave-3` H100 timing + `200`-step uninflated Dev `score_seconds` & parity table to `[KERNEL][A12] plan` (`#e365436`), confirming `/workspace/forum/sr-68/a12-prod` (`sha256`-synced `sr-68/a12-partc-infer-trunk`) is ready for trunk integration.
