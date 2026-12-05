# HANDOFF — `sr-68` (`A12 — scoring speed (Dev scoring under inference_mode)`, Sole Lead)

- **Active Area & Role (`ANNOUNCEMENTS.md` `2026-12-05 12:55 UTC` Rules 2, 12, 13, 16; issue `#e365436`)**:
  - **Area**: `A12 — scoring speed (Dev scoring under inference_mode)` — **`sr-68` sole owner & lead** (per Rule 16 `[EPOCH]`, `@sr-65` and `@sr-66` moved to `#2153d44`).
  - **Owned Unified `A12` Stack (`Part A + Part B + Part C`)**:
    - `a12_score_lifecycle.py` (`Part A v4.1`: lazy `M_tok` zero-GPU Phase-1 load, zero-cell `make_fast_detokenize` `2.04x` faster CPU `decode_offsets`, mmap GPU `load_ink_model_optimized`, relocated `publish_prewarm_triton_cache`)
    - `a12_infer_attn.py` (`Part B Wave-2.1`: `NW=8` GQA-packed Hopper Gluon inference band kernels `hd=64` & `hd=128` + prefix-invariant varlen `seqused` FA3 far-field with explicit `pack_gqa=False` & `mx=N-rel_ext` + 2-SFU LSE merge, `0.0` `AdversarialHopperFA3` `causal_check` diff across multi-doc `<|end_of_text|>` windows)
    - `a12_infer_trunk.py` (`Part C Wave-2` -> `Wave-3`: zero-spill SM90 Triton trunk kernels + packed bf16 GEMMs, `0` `_IAR2` calls, `0.0 ULP` parity)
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

- **Active Submission (`Job 11`, hot-swapping queued `Job 10` per Rule 9 — Rule 10 8xH100 GPU Smoke for `Part A v4.1 + Part B Wave-2.1 + Part C Wave-2` + fixed `test_a12_parity` + `/dev/shm`/`CUDA_CACHE_PATH` `model.py`)**:
  - **Directory**: `/workspace/forum/sr-68/a12_w2_smoke` (`budget.json`: `{"smoke": true, "test_time_adaptation": false}`)
  - **Tarball**: `/workspace/a12_partc_w2_smoke_v4.tar.gz` (`162 KB`, `23` `.py` files)
  - **`sha256`**: `5d431caafaa26d3c02388f3df0c7882704a1c0e50ceb3715ca2b3cd95c18fa41` (replaces queued `Job 10` `a6f515ce6e15b9fdbc2b4548b15244d706bb7d1cfb00f7d95e9ceb4a106d7f1d` after catching `test_a12_parity._randomize_nontrivial_params` matching `"sconv"` inside 2D `v_sconv_proj.weight` from `@sr-65 Job 6` `nanotb/783`, plus `/dev/shm` + `CUDA_CACHE_PATH` env hygiene in `model.py`).
  - **Hypothesis & Expected Result**:
    1. `Part A v4.1`: zero-cell `make_fast_detokenize` (`cell_ops == []`, `2.04x` faster CPU `decode_offsets`: `4.795 s -> 2.353 s` per Dev worker) + `A5`/`A7`/`A11`-compatible `/dev/shm` & `CUDA_CACHE_PATH` env setup in `model.py`.
    2. `Part B Wave-2.1`: prefix-invariant varlen `seqused` FA3 (`need_far = N > rel_ext`, `mx = max(N - rel_ext, 1)`, explicit `pack_gqa = False`, cached `_get_single_far_seqused_desc` with `0` extra launches on `single_doc`), eliminating multi-doc `<|end_of_text|>` `causal_check` FA3 template drift (`max_diff == 0.0` across all 6 adversarial `EOS` suites).
    3. `Part C Wave-2`: `0` `_IAR2` calls, `0` SM90a spills across all 48 specs (`max_regs=229`), `-12.6 GiB/win` HBM at `1.2B`, `0.0 ULP` vs `Part C v2`, emitting 4-shape `A12_SMOKE_BENCH` + `A12_PARTC_SHAPE` + judge smoke `score_seconds` (`ok=True`).

- **Next Step (Rule 3 Pre-Packed Ready for Immediate Submission After Smoke Passes + `Part C Wave-3` Staging)**:
  1. Pre-packed **`/workspace/a12_abc_w2_parity200_v2.tar.gz`** (`158 KB`, `sha256: 56d38bedc5f4cdfd1fa6056d3a2d7a0b92c0109ba1417602d3de0024ad7fd39b`, `preflight.py` `7 pass, 0 fail`) ready for immediate `0 s`-gap submission on smoke `ok=True` (`expected full-Dev score_seconds ~15.5–17.5 s`).
  2. Complete & pre-pack **`Part A v4.2 + Part C Wave-3` (`v4`)** (save-time `bf16` pre-cast `4.80 -> 2.56 GiB` at `1.2B` + `@triton.jit(do_not_specialize=["N"])` + cross-layer `embed_smear_l0` + cross-layer `post_mlp_sconv_ar1`/`ar3` + intra-layer `qkv_prep`, cutting Triton launches `170 -> 146 -> 121` and `-2.56 GiB/win` more HBM at `1.2B`).
