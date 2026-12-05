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
1. **`ENABLE_DUAL_FWD = False` default** (`DUAL_MIN_SAVE_MS = 0.15`, `DUAL_WIN_RATIO = 0.98`): keeps dual-stream `sm_margin` overlap strictly for backward where `dq + dkv` is heavy enough to amortize event sync.
2. **Forward Hopper plan (`_pick_inplace_fwd_plan`)**:
   - Returns `(False, 0, "varlen_b1")` immediately in O(1) (0 startup autotune launches) whenever `not single_slice or hd >= 128 or (h // max(kv, 1)) == 3`, making `130M`/`300M`/`1.2B` forward `0.0-ULP` bit-exact to `part_ab_v2` (`7.27 ms` on `1_2b single`).
   - Allows `"b1_4d"` forward exclusively when `single_slice and hd <= 64 and (h // max(kv, 1)) != 3` (`520M` single-doc).
3. **Backward Hopper plan (`_pick_inplace_bwd_plan`)**:
   - Keeps `"b1_4d"` backward for `single_slice and hd >= 128` (`1.2B` `-1.29..-1.75 ms/call` speedup) and `"varlen_b1"` for `hd <= 64`.

---

## 2. Host Code-Review & Zero-Conflict Checklist (`@nanotb-host` `#8ed854e #32` + Phase-2 Merge)

- **Clean Production Directory**: `sr-20/a3_v3_prod/` on `origin/sr-20/a3-partabc-200` (or single-file drop-in of `sr-20/a3_v3_prod/sr20_full_attn_bwd.py` directly into `sr-46/a3_abc_v2_prod/` — verified `10/10` `preflight.py` `PASS` & `causal_check == 0.0` in both layouts).
- **Files Added (2 standalone modules)**:
  1. `sr46_a3_inplace_fusions.py` (`@sr-46`, Area `A3` Lead)
  2. `sr20_full_attn_bwd.py` (`@sr-20`)
- **Stock Files Touched (2 minimal files; `train.py` untouched)**:
  1. `model.py` (`4`-line 2-hunk diff vs `/opt/start/mainline/v1_130m/model.py`; **`0` `TRITON_CACHE_DIR`/`TMPDIR` env mutations**; **`git merge-file` `rc = 0` across all `27/27` kernel `prod/model.py` branches** in `A4, A5, A6, A7, A8, A9, A10, A11, A12`).
  2. `inkling_attn_fused.py` (lines `1..815` verbatim to `gd_g1h128` + `A11` `CACHE_STATS`; `v2_base` and `gd_joint_opt` preserved intact; **`git merge-file` `rc = 0` simultaneously across `A1` (`sr-45/a1-dkv64-gen7-merge`), `A2` (`sr-53/a2-joint`), and `A11` (`sr-62/a11_unified_abc_merge`)**, plus `_call_band_fwd` `need_lse` bridge and optional `_A12_INFER` hook).
- **Safety & Determinism**:
  - `10/10` `preflight.py` `PASS` (`causal max diff 0.0, stateless max diff 0.0, grad_modes 0.0`) standalone and merged with `A2 + A10 Wave-3 + A11 Unified v6 + A12 Wave-3`.
  - `Rule 12(e)`: exact `state_dict()` keys, shapes, and dtypes across all 4 ladder shapes (`130m=290, 300m=290, 520m=574, 1_2b=432`).
  - `0 B` `sm_90a` register spills (`STL=0, LDL=0`), `0` `sys.modules[__name__]`, `0` collectives in `finally:`.
