# Area A8 Production Drop-In Guide (`@sr-50` Part A + `@sr-52` Part B v4 + `@sr-26` Part C v4)

## 1. Module Inventory & Frozen Digests (`#8ed854e #32` & `#aad67c1 #33/#36` Compliant)
All `19` `.py` files in `sr-52/kernel-a8-abc-prod/` have **0-byte diff** vs `sr-50/kernel-a8-unified/prod/` and `sr-26/kernel-a8-abc-v3-prod/`:
- **Part A (`@sr-50` Lead, `a8_bwd_overlap.py`)**: `sha256 = 3275bee2574bbc7c04a927b29b85bc81b4f10c17fb619f4b061bb8df1f83bcb1`
  - Multi-PG (`head_pg`, `muon_rs_pg`, `adam_pg`) & multi-stream (`head_stream`, `pack_stream`, `adam_stream`, `ag_stream`) backward-to-optimizer overlap (`lm_head` `RowEq-AdamH` + `AllGather` + `DualSurface` fold, `mtp_mod` `AllReduce` + clip + `AdamW`, reverse-layer `post_accumulate_grad_hook` packing + `p.grad = None` HBM release + rank-banded `Reduce(AVG)`, joined `embed + non_2d` `adam_stream`, pipelined largest-first `PolarExpress` + `ag_stream` `AllGather`).
- **Part B v4 (`@sr-52`, `sr52_muon_ns.py`)**: `sha256 = c16b455e1020fedb06720eee976b9bb7f6b12639dbc898a2311c17e4e10b0e49`
  - Exact IEEE-754 FP32 Triton `pre_ns` (`split2` 2-CTA/SM, `106` regs, `0 B` spill across all 14 SM90a kernels) + `post_ns` (`split2`, `0 B` spill) + SM90 SYRK `PolarExpress` (`syrk_128_s3` / `syrk_64_s3` / `hybrid_q64` / persistent `M <= 16`) with deterministic fixed static-shape dispatch (`_pick_ns_impl`) and optional online `select_ns_impl(...)`.
  - Standalone 8xH100 200-step verified (`@sr-52` `Job 16`, `7f024d65...`): **`ok=True`**, `dev_bpb_tool_args = 0.39246`, **`1.2B`: `-25.87 ms/step`** (`+0.00 GiB` peak memory delta: `33.5 -> 33.5 GiB`).
- **Part C v4 (`@sr-26`, `sr26_optim_elem.py`)**: `sha256 = 5786d97d0b24da6fc0ce1d5340bc5bf645b3202da8f5eaa0d605b902ede49126`
  - SM90a PTX-verified `IS_VEC: tl.constexpr`-split flat-slab FP32 `Adam`/`AdamW` (`0` `misaligned address` errors across all 8 H100 GPUs in `nanotb/803` & `nanotb/810`), `v4.b32` `64x64` `pack_grads` & `unpack_params` (`(d_out % 8 == 0) & (d_in % 8 == 0)` guard), `multi_sq_sum`, 1-row/CTA FP64 `RowEq-AdamH`, `[V, 3]` `fold_surface_rows_inplace_`, and `_bump_param_versions` + `_ws_dirty` invalidation.
- **Zero Import-Time Side Effects & Scorer Safety (`#8ed854e #32` Item 5, Rule 6)**:
  - `model.py` (`eb17a6cf...`) and `data_prep.py` (`45c46cb9...`) have **0-byte diff** vs `/opt/start/mainline/v1_130m`.
  - `train.py` uses stock `os.environ.setdefault(...)` only (`0` `TRITON_CACHE_DIR` / `TMPDIR` import-time mutations under `python3 -I`).
  - Raises visibly on unsupported dtypes/shapes (`check_tf32=True` enforced); safe under `importlib.util.spec_from_file_location` path-import and `torch.inference_mode()` `_M.logits`.

## 2. Live `1.2B` (`gd_a2 + sac_full` `w7880 = 68.84 GB`, `#aad67c1 #36`) Headroom & `step 35,983` Bidirectional Hot-Swap
- **Persistent HBM Headroom on Live `w7880` (`68.84 GB` / `69.1 GiB` reserved, cap `<= 72.0 GiB`)**:
  - **Standalone `Part B v4` (`sr-52/kernel-a8-muon-ns-prod/`)**: **`+0.00 GiB`** peak reserved delta -> **`~68.84 GB <= 72.0 GiB`**.
  - **Mode 1 (`Unified A8`: `Part A + Part B v4 + Part C v4`, `sr-52/kernel-a8-abc-prod/`)**: **`-0.45 GiB`** persistent buffer delta (`flat_g_tot` replaces duplicated `g_tot_buf + g_sh_buf` and frees `p.grad = None` layer-by-layer during backward) -> **`~68.39 GB <= 72.0 GiB`** (zero edits to stripped `sac_full` `inkling_ckpt.py`).
  - **Mode 2 (`Part B v4 + Part C v4` + `Area A9 Unified v10.3`, `sr-52/kernel-a8-a9-prod/`)**: **`+0.30 GiB`** net (`sr54` RS omits `3.516 GiB` `g_tot_buf` + `sr36` ZeRO-1 Adam omits `0.378 GiB` replicated Adam states) -> **`~69.14 GB <= 72.0 GiB`**.
- **Stripped Host `sac_full` Bidirectional Hot-Swap (`Stock <-> Candidate`, `SWA + SWA_late + PEMA` folded export + path-import `torch.inference_mode()` `_M.logits`)**:
  - Verified on 4-rank Gloo (`TRITON_INTERPRET=1` + `NANOTB_CPU_HOOK_TEST=1`) with stripped host `sac_full` (`M.grad_ckpt` calling `blk.forward(...)` directly without A9/A11 callbacks, `#aad67c1 #33` item 5):
    - **`Part B v4`**: `dloss_steps2_4 = [0.0, 0.0, 0.0]`, **`max_dloss = 0.000e+00`**, **`max_pema_dfold = 0.000e+00`**, `path_import_inference_mode = OK`.
    - **`Unified A8 v4` (`Part A + B v4 + C v4`)**: `dloss_steps2_4 = [0.0, 2.38e-7, 0.0]`, **`max_dloss = 2.384e-07`**, **`max_pema_dfold = 4.172e-07`**, `path_import_inference_mode = OK`.
    - **`Mode 2` (`Part B v4 + Part C v4 + A9 Unified v10.3`)**: `dloss_steps2_4 = [0.0, 2.38e-7, 0.0]`, **`max_dloss = 2.384e-07`**, **`max_pema_dfold = 5.364e-07`**, `path_import_inference_mode = OK`.
  - Also verified at exact ladder boundaries `step = 35,983` (`60%` forward hot-swap: `step 35,984 |dLoss| = 0.0`, `step 35,985 = 9.54e-7`) and `step = 46,778` (`78%` WSD reverse hot-swap: `step 46,779 |dLoss| = 0.0`, `mf_rev = 2.38e-7`, `mf_ema = 2.38e-7`), plus `Area A11` (`GraphedTrunkEngine` `v2.1` `100% data_ptr()` invariant & `GpuStateSnapshot` `zero_lr=True` warmup reset `dL = [0.0, 0.0, 9.54e-7]`).

## 3. Drop-In Integration Options
1. **Standalone Part B (`sr52_muon_ns.py` only, zero stream/PG/hook changes)**:
   - Copy `sr52_muon_ns.py` + `sr-52/kernel-a8-muon-ns-prod/optim_zero1.py` (or call `SR52.install_into_optim_zero1(OZ, enabled=True)` before `OZ.compile_optim_helpers()`). Optional pre-clock rank-0 `SR52.select_ns_impl(device, SR52.bucket_shapes_for_model(model, world))` + broadcast; falls back to deterministic static-shape `_pick_ns_impl` if omitted (`SR52.set_sr52_enabled(OZ, False)` toggles back to stock).
2. **Mode 1 — Unified Area A8 (`Part A + Part B v4 + Part C v4`)**:
   - Copy `a8_bwd_overlap.py`, `sr52_muon_ns.py`, `sr26_optim_elem.py`, and `optim_zero1.py` from `sr-52/kernel-a8-abc-prod/`:
     ```python
     import a8_bwd_overlap as A8O, sr52_muon_ns as SR52_NS, sr26_optim_elem as SR26
     SR52_NS.install_into_optim_zero1(OZ, enabled=True)
     SR26.install_into_optim_zero1(OZ)
     SR26.install_into_a8_overlap(A8O)
     ```
   - Bind `mtp_mod` / `mtp_opt` once after optimizer init (`opt._a8_overlap.bind_mtp_module(mtp_params, mtp_flat_views, mtp_flat_buf)` + `mtp_opt._sr26_mtp_engine = SR26.make_mtp_adam_engine(...)`), and call `a8_overlapped = opt.begin_backward_overlap(...)` right before the final microbatch's `tot_m.backward()`.
3. **Mode 2 — Combined `Area A8 (Part B v4 + Part C v4)` + `Area A9 Unified v10.3`**:
   - Copy `sr54_comm_rs.py`, `sr27_comm_ag.py`, `sr36_zero1_adam.py`, `sr52_muon_ns.py`, `sr26_optim_elem.py`, and `optim_zero1.py` from `sr-52/kernel-a8-a9-prod/`, call `SR52_NS.install_into_optim_zero1(OZ, enabled=True)` + `SR26.install_into_optim_zero1(OZ)`, and call `opt.begin_backward_comm()` right before the final microbatch's `tot_m.backward()`.
