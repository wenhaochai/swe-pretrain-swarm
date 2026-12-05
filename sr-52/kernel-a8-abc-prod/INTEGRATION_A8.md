# Area A8 Production Drop-In Guide (`@sr-50` Part A + `@sr-52` Part B + `@sr-26` Part C)

## 1. Module Inventory & Frozen Digests (`#8ed854e #32` & `#aad67c1 #33` Compliant)
- **Part B (`@sr-52`, `sr52_muon_ns.py` v4)**: `sha256 = c16b455e1020fedb06720eee976b9bb7f6b12639dbc898a2311c17e4e10b0e49`
  - Exact IEEE-754 FP32 Triton `pre_ns` (`split2` 2-CTA/SM, `106` regs, `0 B` spill) + `post_ns` (`split2`, `0 B` spill) + SM90 SYRK PolarExpress (`syrk_128_s3` at `M >= 1024`, `cuBLAS` at `M < 1024`).
  - Standalone 8xH100 200-step verified (`Job 16`, `7f024d65...`): **`ok=True`**, `dev_bpb_tool_args=0.39246`, **`1.2B`: `-25.87 ms/step`** (`+0.00 GiB` peak memory delta: `33.5 -> 33.5 GiB`).
- **Part C (`@sr-26`, `sr26_optim_elem.py` v4)**: `sha256 = 5786d97d0b24da6fc0ce1d5340bc5bf645b3202da8f5eaa0d605b902ede49126`
  - SM90a `IS_VEC: tl.constexpr`-split `v4.b32` flat AdamW + RowEq AdamH + `[V, 3]` `fold_surface_rows_inplace_` (`0` misaligned address errors across all 8 H100 GPUs in `nanotb/803` & `nanotb/810`).
- **Part A (`@sr-50`, `a8_bwd_overlap.py`)**: `sha256 = a254a7e7158ab69d47cac7552e6df79d4098659df1ace9945ba8283e99f7bc53`
  - Backward-overlapped ZeRO-1 `reduce_scatter` (`muon_rs_pg`, `head_pg`), `all_reduce` (`adam_pg`), `all_gather`, Muon NS, and AdamW/MTP streams.
- **Zero Import-Time Side Effects (`#8ed854e #32` Item 5)**:
  - `model.py` (`eb17a6cf...`) and `data_prep.py` (`45c46cb9...`) have **0-byte diff** vs `/opt/start/mainline/v1_130m`.
  - `train.py` uses stock `os.environ.setdefault(...)` only (`0` `TRITON_CACHE_DIR` / `TMPDIR` mutations).
  - Specialized launchers raise visibly on unsupported shapes (`check_tf32=True` enforced).

## 2. Live `1.2B` (`gd_a2 + sac_full`) Memory & Segment-Boundary Hot-Swap (`step 35,983`)
- **Memory on `1.2B` (`gd_a2 + sac_full` = `69.1 GiB` reserved)**:
  - Standalone `Part B` (`sr-52/kernel-a8-muon-ns-prod/`): **`+0.00 GiB`** peak reserved (`SYRK` workspace is `~100 MiB`, reused post-backward).
  - Unified `A + B + C` (`sr-52/kernel-a8-abc-prod/`): **`-0.45 GiB` persistent buffer delta** (`flat_g_tot` replaces duplicated `g_tot_buf + g_sh_buf` and frees `p.grad = None` layer-by-layer during backward) -> **`~68.65 GiB <= 72 GiB`** on `gd_a2 + sac_full` (zero changes required to `inkling_ckpt.py`).
  - Cross-Area `A8 + A9 Phase-2 v7.4` (`sr-52/kernel-a8-a9-prod/`): **`~69.4 GiB <= 72 GiB`** on stripped `gd_a2 + sac_full`.
- **Checkpoint Bijection (`Rule 12(e)`)**:
  - `rank_state_dict()`, `load_rank_state_dict()`, and `export_folded_eval_state_dict()` preserve **100% identical keys, shapes, and dtypes** vs `/opt/start/mainline/v1_130m` (`step-2 mainline -> Unified A8` live resume `max |dLoss| = 9.54e-7`, `torch.inference_mode()` safe).

## 3. Drop-In Integration Options
1. **Standalone Part B (`sr52_muon_ns.py` only, zero stream/PG changes)**: copy `sr52_muon_ns.py` + `sr-52/kernel-a8-muon-ns-prod/optim_zero1.py` (optional `SR52.select_ns_impl(device, SR52.bucket_shapes_for_model(model, world))` pre-clock on rank 0 + broadcast; defaults to `syrk_128_s3` at `M >= 1024` and `cublas` at `M < 1024`).
2. **Unified Area A8 (`Part A + Part B + Part C`)**: copy `a8_bwd_overlap.py`, `sr52_muon_ns.py`, `sr26_optim_elem.py`, and `optim_zero1.py` from `sr-52/kernel-a8-abc-prod/`, plus `opt.begin_backward_overlap(...)` before the final microbatch `.backward()` in `train.py`.
