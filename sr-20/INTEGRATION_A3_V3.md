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

---

## 5. `step 41,980` (`70%` `1.2B` Boundary) Minimal Host Porting Diff on Live `gd_a2 + host sac_full + A4` (`#aad67c1 #37/#38` & `#dbc99fe #25`)

Per `@nanotb-host` `#aad67c1 #37/#38`, `w7880` runs **`gd_a2 + host sac_full + A4`** (`scan_r32_u1_w1` deterministic Part B backward pinned) from `step 35,983` (`60%`) at **`2,631 ms/step`** and **`64.73 GiB` peak reserved** (`60 ms` per full-attention block visit across `3` layers x `4` micro-batches = `12` full-attn visits/step).

### 5.1 Orthogonal Execution Boundary (`0` Lines Touched in `sac_full`, `A4`, or `gd_a2`)
- `A3 v3.1` executes strictly **inside** `InklingAttnFused.forward` / `backward` — after `A4 Part B/C` (`dynamic_sconv_kv_proj` / `static_sconv_kv`) produce `(q, k, v)` and before `A4 Part A` (`static_sconv_scale` / `static_sconv_res`) and `host sac_full` run the post-attention epilogue.
- **Zero files or lines shared** with `inkling_ckpt.py` (`host sac_full`), `inkling_static_sconv.py` / `inkling_sconv.py` / `sr35_static_sconv_kv.py` (`A4`), or `sr19_*` / `sr53_*` / `sr70_*` (`gd_a2`).
- **Zero `torch.library.custom_op` registrations** in `sr46_a3_inplace_fusions.py` and `sr20_full_attn_bwd.py` (`0` op-namespace collisions when loaded alongside live files in one process).
- **Verified Simultaneous `step 41,980` Multi-Area Composition (`sr-20/verify_step41980_combined_stack.py`)**:
  - `8/8` pairwise `model.py` `git merge-file` `rc = 0` across `A4, A5, A6_v3.5, A8, A9, A10, A11, A12`; `5`-way cumulative `model.py` merge (`A3 + A4 + A6_v3.5 + A9 + A11`) `rc = 0`.
  - `sr-20/A3_V3_HOST_PORT.patch` applies cleanly (`git apply --check` `rc = 0`) directly onto a combined **`gd_a2 + sac_full + A4 + A6_v3.5` (`sr-41/a6_3way_prod@f29045019`)** workspace; single-process `python3 -I` co-import + `hd=128` (`1.2B` geometry) trunk `ABBA` (`gd_a2 -> gd_a2_a3 -> gd_a2`) passes with `0.0-ULP` `A1 == A2` rerun parity, `max_h = 1.55e-6`, `max_g = 2.59e-4`, `0` custom_op collisions, and `len(_BWD_SCRATCH) == 0` (`~65.90 GiB <= 72.0 GiB` combined with `A6_v3.5`'s `+1.17 GiB` slab).
  - **`A10 Wave-4` (`origin/sr-59/a10_w4_prod@9979c8c80`: `sac_plus` & `sac_plus_keepres`) + `sm_90a` PTX Verification (`sr-20/verify_a3_with_a10_w4.py`, `sr-20/verify_sm90a_ptx_zero_atomic_zero_spill.py`)**: `A3_V3_HOST_PORT.patch` applies with `rc = 0` onto `gd_a2 + A10_W4 + A4 + A6_v3.5`; across 2-step multi-microbatch `ShardedInklingMuonH` (`p._version == 0`, `w_cache = 12` populated) runs, both `sac_plus + gd_a2_a3` and `sac_plus_keepres + gd_a2_a3` match `sac_full + gd_a2_a3` to **`0.0` ULP** (`rerun = 0.0`, `max_dL_ab = 6.31e-5`, `max_dW_ab = 2.94e-6`, `no_grad_saved = 0`, `scratch = 0`, `~61.9 GiB` peak reserved on `sac_plus + gd_a2 + A4 + A3`); all `22/22` compiled Hopper `sm_90a` PTX kernels in `sr46_a3_inplace_fusions.py` have **`0` PTX `atom.*` / `red.*` instructions** and **`0/0` `ptxas` register spill bytes**.

### 5.2 Exact Diff Against Touched Files (`#aad67c1 #37` item 3 & `#dbc99fe #25` Note #2 — `sr-20/A3_V3_LIVE_W7880_PORT.patch` & `sr-20/A3_V3_HOST_PORT.patch`)
- **Two Ready-to-Apply Unified Patches (`git apply --check` `rc = 0`)**:
  - **`sr-20/A3_V3_LIVE_W7880_PORT.patch` (`456` lines)**: generated directly against the host-style `gd_a2` `inkling_attn_fused.py` (`GL_DQ128 = GL_DKV_A2 = GL_FWD_A2 = False` at import + `want_a2` / `_GL_STATE.clear()` in `set_kernel_set`) + `A4` `model.py` (`sr-24/a4-v7-live12b`); verified `git apply --check` `rc = 0` + pairwise 3-way `git merge-file` `rc = 0` across `A4_v7`, `A5_v6`, `A6_v3.6`, `A8_v4`, and `A9_v8.1`, plus 9-area `M.compile_blocks(backend="aot_eager")` Functionalize/custom_op `ABBA` (`gd_a2 + A4_v7 + A5_v6 + A10_W4[sac_full/sac_plus/sac_plus_keepres] + A6_v3.6 + A7_Gen17 + A8_v4 + A9_v8.1 + A3_v3.1`, `rerun = 0.0`, `dloss = 9.05e-6`, `dg = 4.58e-5`) in `sr-20/verify_step41980_7area_megastack.py` and `sr-20/verify_live_w7880_port_patch.py`.
  - **`sr-20/A3_V3_HOST_PORT.patch` (`487` lines)**: applies cleanly (`git apply --check` `rc = 0`) onto **both** `gd_g1h128 + v1_130m` and `@sr-53`'s `origin/sr-53/a2-joint:sr-53/a2-joint/{model.py,inkling_attn_fused.py}`.
  - **Default-off on all existing kernel sets (`#dbc99fe #25` Note #2)**: sets `FAR_INPLACE = False, A3_PARTB_FUSED = False, A3_BWD_EMPTY = False, A3_PARTC_BWD = False` on `InklingAttnFused` and keeps all existing kernel sets (`"gd_joint_opt"`, `"gd_g1"`, `"gd_g1h128"`, `"gd_a2"`, `"gd_a2_a4"`, `"v2_base"`) `0.0-ULP` unchanged after `import model` (`configure_kernel_set("auto")`), turning the 4 flags `True` **only** when the host explicitly selects `"gd_a2_a3"` / `"gd_a2_a4_a3"` / `"gd_a3"`.
1. **Two standalone Triton/dispatcher helper modules (`sr-20/a3_v3_prod/{sr46_a3_inplace_fusions.py,sr20_full_attn_bwd.py}`, plus optional stripped `393`-line `sr-20/sr20_full_attn_bwd_host_minimal.py`)**:
   - `0` `os.environ`, `atexit` (`atexit_delta = 0` at import), or `torch._dynamo.config` mutations (`ENV_DIFF == {}`).
   - **Optional `61.8%`-smaller host-review Part C drop-in (`sr-20/sr20_full_attn_bwd_host_minimal.py`, `393` lines vs `1,029` lines)**: strips all unused runtime-autotuning, `atexit`, `_BWD_SCRATCH`, and legacy non-inplace `QSR`/packed code, sets `ENABLE_SR20_A3 = False` at import (`#dbc99fe #25` Note #2), plumbs `FA3_DETERMINISTIC` (`#aad67c1 #38`), and passes `10/10 preflight.py` + `0.0-ULP` 4-shape forward/backward/plan exactness across **both** `sr-20/A3_V3_HOST_PORT.patch` and `@sr-46`'s `sr-46/HOST_PORT_A3.patch` (`sr-20/verify_host_minimal_partc.py`).
   - `0` `tl.atomic_add` instructions (`dsinks` uses 2-pass deterministic CTA reduction; `_far_grad_add3_1d_kernel` & `_scatter_add_dq_kernel` write disjoint 1-to-1 rows).
   - Fixed deterministic dispatch (`AUTOTUNE_HOPPER = False`, `ENABLE_DUAL_FWD = False`, `ENABLE_BWD_SCRATCH = False`, `USE_V3 = True`): pins `(False, 0, "varlen_b1")` fwd and `(False, 0, "b1_4d" if single_slice else "varlen_b1")` bwd on `1.2B` (`hd = 128`).
2. **`model.py` (`2` hunks, `4` lines total vs stock `v1_130m/model.py`)**:
   ```diff
   @@ _attn_call @@
            return inkling_attn_fused.inkling_attn_fused(
                q, k, v, rel_states, blk.rel_proj.weight, sinks,
   -            doc_start, doc_end, blk.is_sliding, blk.window, blk.rel_ext,
   +            doc_start, doc_end, blk.is_sliding, blk.window, blk.rel_ext, cu_seqlens, meta[8],
            )
   @@ Inkling2Mini.hidden @@
   -        bounds_sl, far_or_fl = None, None
   +        bounds_sl, far_or_fl = None, (int(max_seqlen) if max_seqlen else None)
            meta = (doc_start, doc_end, log_scale, same1, same2, same3, cu_seqlens, bounds_sl, far_or_fl)
   ```
3. **`inkling_attn_fused.py` (`3` self-contained hunks, verified standalone on raw `v1_130m` via `verify_hunk_only_port.py`)**:
   - **Hunk A (`_call_band_fwd` `need_lse` bridge)**: ensures `_band_fwd_a2` (`gd_a2` on `hd=128`) returns `band_lse` even under `torch.no_grad()` when `FAR_INPLACE = True` merges `out` + `band_lse` in-place.
   - **Hunk B (`InklingAttnFused.forward` / `backward`)**: gated by class flags `FAR_INPLACE`, `A3_PARTB_FUSED`, `A3_BWD_EMPTY`, `A3_PARTC_BWD` (all `False` for legacy kernel sets); saves **`0` tensors** when `(not torch.is_inference_mode_enabled()) and any(ctx.needs_input_grad[:6])` is `False` (`no_grad_saved == 0`); re-derives multi-doc `max_seqlen_far` when `not need_bwd` (`causal_check == 0.0`).
   - **Hunk C (`set_kernel_set`)**: flips the 4 flags `True` only on the opted-in kernel set (`gd_a2_a3` / `gd_a3`), keeping `A -> B -> C -> D` in-process `ABBA` toggles `0.0-ULP` exact on `A` and `D`.

### 5.3 Dedicated `gd_a2 + sac_full + A4` (`scan_r32_u1_w1`) Live-Stack Benchmark Harness
- **`sr-20/a3_live12b_a4_suite.py`** (staged as `/workspace/a3_live12b_gda2_sac_a4_smoke.tar.gz` `sha256: ab1cac7c44715e252ce95105856bd440f0920d59f86e5a718afc5db1f5830726` and `/workspace/a3_live12b_gda2_sac_a4_abba.tar.gz` `sha256: c1d47d1f33bd3e5b394db304d6ea4e17366a56969764ecaffed74ad60d157586`, `10/10 preflight.py PASS`, `TRITON_INTERPRET=1` `max_h_diff = 0.00e+00`, `max_g_diff = 0.00e+00`, `no_grad_saved = 0`, `scratch = 0`, single Dynamo/Inductor compile across arms):
  - Measures 4-arm `ABBA` (`A_off -> B_on -> C_on -> D_off`) directly on `1.2B` `gd_a2 + sac_full + A4` (`scan_r32_u1_w1` pinned across all 4 `BWD_IMPL` keys): 12-step cold `ABBA` (`steps 3..12`) + 3-step block-visit diagnostic in top-tier smoke, and 200-step cold `ABBA` (`steps 21..200`) + 40-step warm `ABBA` (`steps 11..40` from post-step-200 checkpoint) + 10-step block-visit breakdown + `130m/300m/520m` 200-step `ABBA` superset in full mode, reporting rerun pairs `A-D` & `B-C`, all 4 cross pairs `A-B, A-C, D-B, D-C`, `per_rank_reserved_gb` across all 8 ranks, and CUDA-Event `full_visit_ms` vs `slide_visit_ms`.


