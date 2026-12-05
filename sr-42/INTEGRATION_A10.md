# Area A10 (`1.2B` Memory & Selective Checkpointing) — Phase-2 Integration Guide (`sr-42`, `#aad67c1`)

## 1. Files to Copy (Drop-In, Zero `model.py` Edits)
From `origin/sr-42/kernel-a10-selective-ckpt` (`sr-42/a10_wave3_prod/`):
- **`inkling_ckpt.py`** — replaces stock `inkling_ckpt.py` (100% backwards-compatible `patch(M)`, `split_block`, `legacy_split_block`, `dispatch_block`; leaves `130M`, `300M`, `520M` (`checkpoint_loop=False`) completely untouched; automatically falls back to `legacy_split` when `M.ACTIVE_KERNEL_SET == "v2_base"`).
- **`sr43_sac_ckpt.py`** — Wave-3.3 operator-selective activation checkpointing (`sac_full`, `sac_mm`, `sac_post`, `mlp_only`) with zero `_torch_ckpt` overhead (`_SacSconvScaleFn`, `_SacSconvScaleAddFn`, `_SacMlpTailFn`) and calibrated cross-area HBM knapsack planner (`auto_select_sac_plan`).

## 2. One-Line Wiring in `train.py` (Preserving All Prior Ladder Kernel Sets)
Right after `inkling_ckpt.patch(M)` (and optional `inkling_static_sconv.select_bwd_impl(...)`):
```python
import sr43_sac_ckpt
sr43_sac_ckpt.install(inkling_ckpt, compile_helpers=bool(args.compile and device.type == "cuda"))
```
- **Default mode**: `INKLING_CKPT_MODE="auto"` (`VRAM_UTIL_CAP=0.875` -> `<= 69.26 GiB` on `79.15 GiB` H100, leaving **`> 10.3 GiB` free VRAM**).
- **Zero changes to old ladder kernel sets (`v2_base`, `gd_joint_opt`, `gd_g1h128`, `gd_a2`)**:
  - `inkling_ckpt.set_kernel_set(resolved, legacy_sets={"v2_base", "gd_joint_opt", "gd_g1h128", "gd_a2"})` mirrors `inkling_attn_fused.set_kernel_set(resolved)`: any kernel set in `LEGACY_KERNEL_SETS` executes **100% untouched stock `legacy_split_block`** (`_pre_legacy` + `_attn` + `_post_legacy`), while any newer kernel set (e.g. `gd_a10` / `gd_a2_a10`) runs `18/18 sac_full` with **zero checkpoint / `state_dict` / optimizer state changes** across segment boundaries or in-process ABBA switches.
  - Zero environment / `TMPDIR` / `TRITON_CACHE_DIR` mutations at import in either `inkling_ckpt.py` or `sr43_sac_ckpt.py`, and `0` diff to `model.py`.

## 3. Live 8xH100 `1.2B` (`18L, 2048, 5696, 16/4, hd=128; B=32, micro=1`) Speed & HBM (`Job 9`, `ok=True`)
| Mode | `step_ms_med` | Steady Step-3 `ms` | Speedup vs `legacy_split` | `alloc_gb` | `reserved_gb` | `|dLoss_1|` |
|---|---:|---:|---:|---:|---:|---:|
| `legacy_split` (`gd_g1h128` base) | `3,640.35 ms` | `3,622.60 ms` | `1.000x` | `33.66 GiB` | `34.18 GiB` | `0.0` |
| `fused_split` (`inkling_ckpt`) | `3,474.19 ms` | `3,455.01 ms` | `1.048x` | `34.16 GiB` | `34.84 GiB` | `2.19e-5` |
| `k10` (layer-selective) | `3,205.54 ms` | `3,181.24 ms` | `1.136x` | `52.16 GiB` | `53.15 GiB` | `2.19e-5` |
| Wave-2 `sac_mm_ckpt` (`18/18`) | `3,000.86 ms` | `2,978.13 ms` | `1.213x` | `64.46 GiB` | `64.80 GiB` | `2.19e-5` |
| **Wave-3 `sac_mm` (`18/18`, `0` `_torch_ckpt`)** | **`2,927.44 ms`** | **`2,903.60 ms`** | **`1.244x`** | **`64.46 GiB`** | **`64.74 GiB`** | **`2.19e-5`** |
| **Wave-3 `full16_sac2`** | **`2,903.96 ms`** | **`2,880.04 ms`** | **`1.254x`** | **`68.33 GiB`** | **`68.63 GiB`** | **`2.19e-5`** |
| **Wave-3 `sac_full` (`18/18`, `auto` default)** | **`2,899.66 ms`** | **`2,878.61 ms`** | **`1.258x` (`-744 ms`)** | **`68.83 GiB`** | **`69.24 GiB`** | **`2.19e-5`** |

*(4-arm drift-cancelled `BAAB` 200-step `seed=0` parity + step-100->105 cross-mode resume run currently executing as `Job 10`, `sha256=ef2a32ca6e6804d7ed254c2488be43f5b7f16d6c95a8e0263f894596f37352c5`.)*

## 4. Verified Phase-2 Cross-Area Composition (`A2`–`A11`)
- **`A2` (`sr-53` `5bb143043`) & `A3` (`sr-20`/`sr-46` `a14cde459`)**: `+0.00 GiB` HBM, `0.0`-ULP composable through `IC._pre` / `IC._attn`.
- **`A4` (`sr-24` `G2_EPILOGUE=True, G2_KERNEL=True, G2_BWD2=3`)**: `_sac_attn_post_and_residual` and `_sac_mlp_sac_mm_exec` dispatch `sconv_res_fn` / `sconv_scale_fn` (`store_y=False` -> `0` `sc_out` bytes saved!), reducing `18/18 sac_full` to **`~64.46 GiB`** (`~65.63 GiB` with `A6`).
- **`A5` (`sr-28` `install_a10_g8_bridge`)**: Exact signature match (`save_sc`, `use_ckpt_epilogue`), `0.0`-ULP verified across all Wave-3 modes.
- **`A6` (`sr-41` `dc7dae45b` `mlp_core_sac_mm` + `refresh_model_mlp_cache`)**: Automatically dispatched in `_sac_mlp_sac_mm_exec` (`+0 B` activation HBM) with `+1.173 GiB` persistent BF16 slab accounted in `estimate_plan_peak_bytes` (`14x sac_full + 4x sac_mm = 69.00 GiB` without `A4`; `18x sac_full = 65.63 GiB` with `A4`).
- **`A7` (`sr-47`/`sr-48`/`sr-25`), `A8` (`sr-26`/`sr-52`), `A9` (`sr-54`/`sr-27`/`sr-36`)**: Net `-0.28 GiB` HBM; `inkling_ckpt.dispatch_block` fires `blk._sr27_ag_cb` and `_sac_mlp_sac_mm_exec` fires `blk.gate_proj.weight._sr27_pre_mlp_cb` in exact order regardless of hook install order.
- **`A11` (`sr-62` + `sr-63` `GraphedTrunkEngine` `v2`)**: `sr43_sac_ckpt.install(...)` auto-installs `install_a11_sr63_bridge()` (`L3, L9, L15` full-attn SAC via `sac_full_attn_pre` + `sr63_full_block_post_sac`), honors `NANOTB_CUDA_GRAPHS_CKPT=0` / `--cuda_graphs_ckpt 0`, and budgets `+10.25 GiB` (`v2` zero-copy `next_seg_in`) when `--cuda_graphs 1` is active at `1.2B` (`0` OOMs; note: disabling `Part B` CUDAGraphs at `checkpoint_loop=True` `1.2B` while keeping `A11 Part A + Part C` ON preserves full `18/18 sac_full` speed).
