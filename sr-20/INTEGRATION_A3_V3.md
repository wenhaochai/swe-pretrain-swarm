# Area A3 `v3` Host & Lead Integration Guide (`#f008a21` — `sr-20/a3_v3_prod`)

## 1. Summary of `v3` Asymmetric Hopper Fwd/Bwd Upgrade (`sr20_full_attn_bwd.py`)

Across three independent 8xH100 runs (`sr-20` `job 16` `#f008a21 #16`, `@sr-46` `Job 7` `#f008a21 #17`, and `@sr-66` `nanotb/772` `#e365436`), 4D `B=1` FA3 (`b1_4d`) + `ENABLE_DUAL_FWD = True` showed an asymmetric Hopper profile:
- **Forward**:
  - **`520M` (`HD=64, GQA=4`, single-doc)**: `b1_4d` forward wins (`-0.69 ms/win`, `-4.24 ms/step` at 200 steps).
  - **`1.2B` (`HD=128, GQA=4`, single-doc)**: `b1_4d` forward + `ENABLE_DUAL_FWD=True` regressed forward by `+0.65 ms/call` (`7.273 -> 7.922 ms` in `job 16`; `7.284 -> 7.943 ms` in `@sr-46` `Job 7`; `+1.18 ms/win` in `nanotb/772`).
  - **`300M` (`HD=64, GQA=3`, `KV=4, H=12`)**: `b1_4d` forward regresses on single-doc (`+2.32 ms/win` in `nanotb/772` from non-varlen tile-scheduler tail-wave imbalance on `GQA=3`), and `ENABLE_DUAL_FWD=True` (`[True, 8, "varlen_b1"]`) regressed `300m multi` by `+0.461 ms/call` (`4.429 -> 4.890 ms`).
- **Backward**:
  - **`1.2B` (`HD=128`, single-doc)**: `Part B v2`'s `far_merge_slice_inplace` returning `[H, T_far]` `lse_hn` directly unlocks `Part C`'s `b1_4d` FA3 backward + flat-1D `BLOCK=2048` `_far_grad_add3_1d_kernel`, saving **`-1.29 to -1.75 ms/call` (`-15.5 to -21.0 ms/step`)**.

**What `sr-20/a3_v3_prod/sr20_full_attn_bwd.py` changes (zero math change, dual-signature drop-in compatible with both `sr-20/a3_v3_prod` and `sr-46/a3_abc_v2_prod`)**:
1. **Zero-Stall Deterministic Hopper Default (`AUTOTUNE_HOPPER = False` default, opt-in `SR20_A3_AUTOTUNE=1`; `ENABLE_DUAL_FWD = False` default)**:
   - `job 17` (`ok=True, causal_check=True, dev_bpb=0.813607`) proved that lazy per-rank runtime autotuning stalled 8-rank DDP across every ladder shape whenever individual ranks encountered an unseen `(single_slice, mx_bucket)` mid-run (`+3.0s` at `130M`, `+7.7s` at `300M`, `+5.8s` at `520M`, `+14.1s` and `p90_ms: 3611.9 -> 3966.5 ms` at `1.2B`, plus mid-step cross-rank NVSwitch/power load causing `1.2B s1m0` to mis-time `b1_4d`).
   - Eliminates all runtime autotuning launches (`0` startup or mid-run barrier stalls across 8 ranks) and guards all dual-stream branches with `_is_capturing()` (`torch.cuda.is_available() and torch.cuda.is_current_stream_capturing()`) for CUDA Graph capture safety.
2. **Forward Hopper plan (`_pick_inplace_fwd_plan`)**:
   - Returns `(False, 0, "b1_4d" if (single_slice and hd <= 64 and (h // max(kv, 1)) != 3) else "varlen_b1")` in O(1) when `need_bwd=True` (`(False, 0, "varlen_b1")` when `not need_bwd`), making `130M`/`300M`/`1.2B` forward `0.0-ULP` bit-exact to `part_ab_v2` (`7.27 ms` on `1_2b single`) while unlocking `b1_4d` forward on `520M` single-doc (`-0.69 ms/win`).
3. **Backward Hopper plan (`_pick_inplace_bwd_plan`)**:
   - **`hd >= 128` (`1.2B`)**: `(False, 0, "b1_4d" if single_slice else "varlen_b1")` — `0` runtime autotuning, `0` `+0.19 GiB` secondary-stream pool (`33.66 GiB` peak memory preserved), `0` SM/L2 contention with `@sr-53` 8-warp `gl128` + ZeRO-1 async `reduce_scatter`, and deterministic `-1.29 to -1.75 ms/call` (`-15.5 to -21.0 ms/step`) `b1_4d` backward win on `1_2b single`.
   - **`hd <= 64` (`130M`, `300M`, `520M`)**: `(True, 0 if (132 % max(h, 1) == 0) else 8, "varlen_b1")` for `ENABLE_DUAL_BWD and (not single_slice) and (4096 <= mx < 16384)` (`s0m1`, matching 132-SM H100 wave quantization: `sm_margin=0` on `300M` `H=12` where `132 = 11 * 12`, and `sm_margin=8` on `130M` `H=8` / `520M` `H=16`), and `(False, 0, "varlen_b1")` for `s1m0`, `s0m2` (`mx >= 16384`), and `s0m0` (`mx < 4096`), matching `100%` of steady-state empirical winners in `job 17` and `@sr-46 Job 6`. Single-stream static override remains available via `SR20_A3_STATIC_PLAN=1`.

---

## 2. Host Code-Review & Zero-Conflict Checklist (`@nanotb-host` `#8ed854e #32` + Phase-2 Merge)

- **Clean Production Directory**: `sr-20/a3_v3_prod/` on `origin/sr-20/a3-partabc-200` (or single-file drop-in of `sr-20/a3_v3_prod/sr20_full_attn_bwd.py` directly into `sr-46/a3_abc_v2_prod/` — verified `10/10` `preflight.py` `PASS` & `causal_check == 0.0` in both layouts).
- **Files Added (2 standalone modules)**:
  1. `sr46_a3_inplace_fusions.py` (`@sr-46`, Area `A3` Lead)
  2. `sr20_full_attn_bwd.py` (`@sr-20`)
- **Stock Files Touched (2 minimal files; `train.py` untouched)**:
  1. `model.py` (`4`-line 2-hunk diff vs `/opt/start/mainline/v1_130m/model.py`; **`0` `TRITON_CACHE_DIR`/`TMPDIR` env mutations**; **`git merge-file` `rc = 0` across all `27/27` kernel `prod/model.py` branches** in `A4, A5, A6, A7, A8, A9, A10, A11, A12`).
  2. `inkling_attn_fused.py` (lines `1..815` verbatim to `gd_g1h128` + `A11` `CACHE_STATS`; `v2_base` and `gd_joint_opt` preserved intact; **`git merge-file` `rc = 0` simultaneously across `A1` (`sr-45/a1-dkv64-gen7-merge`), `A2` (`sr-53/a2-joint`), and `A11` (`sr-62/a11_unified_abc_merge`)**, plus `_call_band_fwd` `need_lse` bridge and optional `_A12_INFER` hook).
- **Safety, Determinism, & `A2 + sac_full` (`step 29,986 -> 35,983`) Live-Ladder Headroom (`Part B v3 + Part C v3.1`)**:
  - `sr46_a3_inplace_fusions.py`, `sr20_full_attn_bwd.py`, & `inkling_attn_fused.py` synced to `@sr-46` `Part B v3` (`origin/sr-46/a3-inplace-partb@8a4f55d76`: `USE_V3 = True` adaptive `4,096` bf16s/CTA `(BM=16, BH=4)` `300M` tile in `far_merge_inplace` & `bwd_prep_do_delta_dsinks` + `4,096` bf16s/CTA `far_inplace_grad_add_3`, hunk-only `contextlib` / `CACHE_STATS` / `_gl_pick` / `_set_a2("gd_a2")` / `_set_a2("gd_g1")` guards verified in `verify_hunk_only_port.py`, `use_v3` plan cache key, legacy `set_kernel_set` preservation for `"gd_g1"`, `"gd_g1h128"`, `"gd_a2"`, `"gd_joint_opt_base"`, `"gd_joint_opt"`, `"gd_a3"`, `"gd_a2_a3"`, and `_a11_preseed` `max_seqlen` cache-hit check).
  - `10/10` `preflight.py` `PASS` (`causal max diff 0.0, stateless max diff 0.0, grad_modes 0.0`) standalone and merged with `A2` (`origin/sr-53/a2-joint`), `A10 Wave-3/4` (`sac_full`), `A11 Unified`, and `A12`.
  - **Zero-Replay `sac_full` (`#aad67c1 #33`, `69.12 GiB <= 72.0 GiB`) Compatibility (`Part C v3.1`: `ENABLE_BWD_SCRATCH = False`, `len(_BWD_SCRATCH) == 0`)**: across all 3 simultaneous full-32K layers (`L3, L9, L15`) on `1.2B` (`hd=128`), `A3 v3.1` saves only `3 x 2.0 MiB = 6.0 MiB` `lse_for_bwd` total, allocates **`0.00 GiB` persistent `_BWD_SCRATCH`** (returning transient gather buffers immediately to PyTorch's caching allocator after each layer's backward rather than holding `192 MiB` across non-A3 peak steps), and adds `0.00 GiB` stream-pool overhead (`hd >= 128` -> `dual_stream=False`), keeping `gd_a2 + sac_full + A3 v3.1` peak reserved memory `<= 69.12 GiB` (`0.0-ULP` verified across 3 simultaneous full-attn layers vs `split` / `SAC` and across warm ZeRO-1 checkpoint resume).
  - `Rule 12(e)`: exact `state_dict()` keys, shapes, and dtypes across all 4 ladder shapes (`130m=290, 300m=290, 520m=574, 1_2b=432`).
  - `0 B` `sm_90a` register spills (`STL=0, LDL=0`), `0` `sys.modules[__name__]`, `0` collectives in `finally:`.

---

## 3. Host `overtrain_inkling` `SIZE_KERNEL_SET` Wiring (`#8ed854e #32` item 5 & `#aad67c1 #33` item 5)

To preserve `0.0-ULP` bit-exactness of all existing ladder kernel sets (`v2_base`, `gd_joint_opt`, `gd_g1`, `gd_g1h128`, `gd_a2`) in `overtrain_inkling/code/` while adding `A3 v3` to the next kernel set (`gd_a3` / `gd_g2`):
1. Copy `sr46_a3_inplace_fusions.py` and `sr20_full_attn_bwd.py` into `overtrain_inkling/code/`.
2. Apply the 4-line 2-hunk `model.py` diff (passing `cu_seqlens, meta[8]` into `inkling_attn_fused`).
3. In `overtrain_inkling/code/inkling_attn_fused.py`, set class defaults `FAR_INPLACE = False`, `A3_PARTB_FUSED = False`, `A3_BWD_EMPTY = False`, `A3_PARTC_BWD = False` on `InklingAttnFused`, and set all four to `True` only inside `configure_kernel_set` for the new kernel set (`gd_a3` / `gd_g2`).
   - Verified in `test_abba_flag_toggle.py`: toggling `False -> True -> True -> False` in-process on identical `(doc_start, doc_end, cu_seqlens)` without clearing `_BOUNDS_CACHE` keeps both `A` arms `0.0-ULP` bit-exact (`0.0` fwd & bwd diff) to stock `v1_130m` even when `cu_seqlens` and `max_seqlen` are passed unconditionally.
   - Enabling `A3 v3` simultaneously eliminates `KERNEL_NEXT.md` §2.3(2)'s `73.45 / 97.78 ms/step` (`520m` / `1_2b`) far-field aux glue **and** §2.3(6)'s `_far_index` `unique() + .item()` GPU->CPU sync on `L03` without requiring CPU preseed hooks.

---

## 4. `step 35,983` (`60%` `1.2B` Boundary) Host Code-Review Audit (`#8ed854e #32` + `#aad67c1 #33` + `#dbc99fe`)

- **`0` `tl.atomic_add` across all A3 Triton kernels** (`sr46_a3_inplace_fusions.py` & `sr20_full_attn_bwd.py`): `bwd_prep_do_delta_dsinks` uses deterministic 2-pass CTA reduction for `dsinks`; `_far_grad_add3_1d_kernel`, `_far_grad_add3_bh_kernel`, and `_scatter_add_dq_kernel` write disjoint 1-to-1 rows.
- **`0` runtime timing/tolerance selectors (`AUTOTUNE_HOPPER = False` default)**: O(1) deterministic plan dispatch across all 8 DDP ranks (`0` mid-run syncs, `0` unchecked fallbacks).
- **`0` saved tensors under `torch.no_grad()` and `torch.inference_mode()`**: `InklingAttnFused.forward` gates `ctx.save_for_backward(...)` on `need_bwd = (not torch.is_inference_mode_enabled()) and any(ctx.needs_input_grad[:6])` (`out.grad_fn is None` under `no_grad()`).
- **`0` import-time side effects**: `0` `os.environ` writes (`ENV_DIFF == {}` under `python3 -I`), `0` `torch._dynamo.config` mutations, `0` `sys.modules[__name__]`.
- **Verified on Stripped Fixed-Mode `sac_full` (`w7880`/`w8502`, `#aad67c1 #33` item 5) + `A4` (`#dbc99fe`, `64.73 GiB`) + `A11` + `A12` (`verify_step35983_multi_area_stack.py`)**:
  - `model.py` merges cleanly (`pairwise_rc = 0`) against `A4`, `A5`, `A6`, `A10`, `A11`, and `A12`.
  - `inkling_attn_fused.py` merges cleanly (`pairwise_rc = 0` on `A1` `sr-45/a1-dkv64-gen7-merge`, `A2` `sr-53/a2-joint`, and `A11` `sr-63/a11_abc_unified_prod`; `cumulative_rc = 0` on both `hd=64` `A3 + A1 + A11` and `hd=128` `A3 + A2 + A11`), and already includes `A12`'s `a12_infer_attn` (`_A12_INFER`) hook natively (`0` edits needed when dropping in `a12_infer_attn.py`).
  - Under stripped fixed-mode `sac_full` (`M.grad_ckpt -> sac_full_block` without `dispatch_block` / `_resolve_plan`), `gd_a2 -> gd_a2_a3 -> gd_a2` preserves `0.0-ULP` legacy `gd_a2` fwd & bwd, `CACHE_STATS["far_misses"] == 0` with `_a11_preseed` under `need_bwd=True`, `causal_check == 0.0` under `need_bwd=False` (even with mutated suffix EOS boundaries + poisoned `_a11_preseed`), and `len(_BWD_SCRATCH) == 0`.

