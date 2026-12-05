# Area A8 (`#ef2e3eb`) — Surgical Host Integration Guide (`Unified A8 v4`: `Part A + Part B v4 + Part C v4`)

## 1. Drop-In Files & Ownership (`Rule 13`, `origin/sr-50/kernel-a8-unified:sr-50/kernel-a8-unified/prod/`)

| Component | File | Owner (`Rule 13`) | `SHA-256` | What It Accelerates & Guarantees |
|---|---|---|---|---|
| **Part A** | `a8_bwd_overlap.py` | `@sr-50` (lead) | `3275bee2574bbc7c04a927b29b85bc81b4f10c17fb619f4b061bb8df1f83bcb1` | Multi-PG (`head_pg`, `muon_rs_pg`, `adam_pg`) & multi-stream (`head_stream`, `pack_stream`, `adam_stream`, `ag_stream`) backward-to-optimizer overlap: 100% overlaps `lm_head` `RowEq-AdamH` + `AllGather` + `DualSurface` fold and `mtp_mod` `AllReduce` + clip + `AdamW` behind `tot_m.backward()`, reverse-layer `post_accumulate_grad_hook` packing + `p.grad` HBM release + rank-banded `Reduce(AVG)` (`1.000x` exact bytes), joined `embed + non_2d` `adam_stream`, and pipelined largest-first `PolarExpress` + `ag_stream` `AllGather`. |
| **Part B v4** | `sr52_muon_ns.py` | `@sr-52` | `c16b455e1020fedb06720eee976b9bb7f6b12639dbc898a2311c17e4e10b0e49` | SM90a `2-CTA/SM` `106`-reg `split2` `_syrk_q_ss_kernel` (`0 B` spill across all 14 SM90a kernels), persistent `M <= 16` NorMuonH kernel, `syrk_128_s3` / `syrk_64_s3` / `hybrid_q64` `PolarExpress` with online `select_ns_impl(...)`, piggybacked `CLEAR_SC`/`CLEAR_USQ`, and zero-allocation `muon_shard_step_{row,col}{,_wd}`. |
| **Part C v4** | `sr26_optim_elem.py` | `@sr-26` | `5786d97d0b24da6fc0ce1d5340bc5bf645b3202da8f5eaa0d605b902ede49126` | SM90a-PTX-verified `IS_VEC: tl.constexpr` flat-slab FP32 `Adam`/`AdamW` (`IS_VEC=True`: `shared=0 B`, `v4=9`, `spills=0`; `IS_VEC=False`: `shared=0 B`, `v_ops=0` in PTX), `40`-reg `v4.b32` `64x64` `pack_grads` & `53`-reg `unpack_params` (`(d_out % 8 == 0) & (d_in % 8 == 0)` fast-run guard), `20`-reg `multi_sq_sum`, 1-row/CTA IEEE-754 FP64 `RowEq-AdamH`, `fold_surface_rows_inplace_`, and C++ `TensorImpl::_version` (`_bump_param_versions`) + `_ws_dirty` invalidation. |

- **Zero edits to `model.py` or `data_prep.py`** (`0-byte diff` vs `/opt/start/mainline/v1_130m`), **zero import-time `TRITON_CACHE_DIR` / `TMPDIR` mutations** (`#8ed854e #32` item 5), **`torch.inference_mode()` safe**, and **100% checkpoint-key & segment-boundary hot-swap compatible** (`stock <-> A8`).

---

## 2. Two Supported Integration Modes

### Mode 1: Standalone Unified Area A8 (`Part A + Part B v4 + Part C v4` on Mainline `optim_zero1.py`)

1. **`optim_zero1.py` (`+23 / -0` lines, see `prod/optim_zero1.py`)**:
   - In `ShardedInklingMuonH.__init__`: `import a8_bwd_overlap as A8O; self._a8_overlap = A8O.A8BackwardOverlapEngine(self, model)`
   - Add `begin_backward_overlap(self, **kwargs)` and delegate `step(...)` when `self._a8_overlap.enabled`.
2. **`train.py` setup (called once before `OZ.compile_optim_helpers()`)**:
   ```python
   import a8_bwd_overlap as A8O
   import sr52_muon_ns as SR52_NS
   import sr26_optim_elem as SR26

   SR52_NS.install_into_optim_zero1(OZ, enabled=True)
   SR26.install_into_optim_zero1(OZ)
   SR26.install_into_a8_overlap(A8O)
   # Optional rank-0 online selector + broadcast of SR52_NS.NS_IMPL (falls back cleanly to heuristic if omitted)
   ```
3. **Bind `mtp_mod` & `mtp_opt` once after optimizer creation**:
   ```python
   if getattr(opt, "_a8_overlap", None) is not None:
       opt._a8_overlap.bind_mtp_module(mtp_params, mtp_flat_views, mtp_flat_buf)
   mtp_opt._sr26_mtp_engine = SR26.make_mtp_adam_engine(
       mtp_opt, mtp_params, mtp_flat_buf, max_grad_norm=1.0
   )
   ```
4. **Arm overlap right before final microbatch `tot_m.backward()` (`if is_last:`)**:
   ```python
   a8_overlapped = opt.begin_backward_overlap(
       lr=lr_cur, adam_lr=adam_lr_cur,
       gW_full_or_pad=gW_src_for_gloo, head_works_list=head_works,
       mom_cd_frac=mom_cd_cur, batch_mult=batch_mult, fball_radius_scale=1.0,
       mtp_active=mtp_active, mtp_used_params=mtp_used_last,
       mtp_opt=mtp_opt, mtp_lr=mtp_lr_cur,
   )
   tot_m.backward()
   ```
   When `a8_overlapped` is `True`, `opt.step(...)` finishes the overlapped step and `mtp_opt` has already stepped on `head_stream` (`if mtp_active and not a8_overlapped:` guards the post-backward MTP fallback).

---

### Mode 2: Combined Phase-2 (`Area A8 Part B v4 + Part C v4` + `Area A9 Unified v9.3 / v10.3`)

When `Area A9` (`sr54_comm_rs.py` + `sr27_comm_ag.py` + `sr36_zero1_adam.py` + `A9` `optim_zero1.py`) owns backward `ReduceScatter`, cross-step `AllGather`, and ZeRO-1 sharded Adam (`opt.adam_flat_buf = None`), install `Part B v4` + `Part C v4` directly onto `A9`'s `optim_zero1` module (`0` extra hooks needed):

```python
import sr52_muon_ns as SR52_NS
import sr26_optim_elem as SR26

SR52_NS.install_into_optim_zero1(OZ, enabled=True)
SR26.install_into_optim_zero1(OZ)
```

- **Verified Phase-2 Multi-Area Composability (`TRITON_INTERPRET=1` + `NANOTB_CPU_HOOK_TEST=1`)**:
  - **`8`-Rank Bidirectional Live Checkpoint & Ladder-Boundary Hot-Swap (`Stock <-> Unified A8 v4`, `SWA + SWA_late + PEMA`, `step 35,983`, **`step 41,980` (`70%` switch window)**, & `step 46,778`)**: `37/37` `rank_state_dict` keys identical (`swap_step3_dloss = 0.0`, `reverse_swap_step5_dloss = 0.0`, `max_pema_folded_eval_diff = 2.09e-7`); at live `1.2B` `60%` boundary `step = 35,983` (`Stock -> Unified A8 v4`), `step 35,984 |dLoss| = 0.0` (`step 35,985 = 9.54e-7`); at **next live `1.2B` `70%` switch window `step = 41,980` (`#aad67c1 #37`, `Stock -> Unified A8 v4` with `Area A4 + Area A12 Wave-3.3`)**, **`step 41,981..41,982 |dLoss| = [0.0, 0.0]`** (`d_ema_logits = 2.46e-5`); at `78%` WSD decay `step = 46,778` (`Unified A8 v4 -> Stock`, `mom_cd_frac = 0.25`, `update_swa(include_late=True)`, `update_ema(pema_gamma=4.0)`), `step 46,779 |dLoss| = 0.0` (`mf_rev = 2.38e-7`, `mf_ema = 2.38e-7`).
  - **`A8 v4 x Unified A9 v9.3 / v10.3` (`4` ranks)**: `step_dloss = [0.0, 0.0, 0.0, 0.0]`, `max_dloss = 0.0`, `max_folded_eval_diff = 8.49e-6` (`A8_V4_X_A9_V93_PASS`).
  - **`Unified A8 v4 x Area A11` (`sr63_cuda_graphs` `v2.1`/`v2.3` `K+1` Super-Segments + `sr64_startup_compile` `GpuStateSnapshot` `zero_lr=True` warmup reset + `n_micro=2` + `inference_mode`)**: `GraphedTrunkEngine` `step_dloss = [0.0, 2.82e-8, 2.42e-8]`, `max_dp = 1.06e-5`, `max_dmtp = 2.63e-7`, `100% data_ptr()` invariant (`A8_X_A11_GRAPHED_TRUNK_PASS`); `GpuStateSnapshot` `zero_lr=True` warmup -> `snap.restore(model)` -> `opt.reset_from_model()` -> steps `1..3` `dL = [0.0, 0.0, 9.54e-7]`, `max_fold = 2.25e-6`, `max_mtp = 6.65e-7`.
  - **`A8 v4 x Unified A9 v9.3 x Area A11` (`sr63_cuda_graphs` `v2.1` + `n_micro=2` + `inference_mode`)**: `step_dloss = [0.0, 1.79e-7, 1.19e-7]`, `max_dfold = 5.81e-7`, `max_deval_logits = 4.29e-6`, `100% data_ptr()` invariant (`A8_X_A9_X_A11_PASS`).
  - **`A8 v4 x Area A10 (`sr43_sac_ckpt` Wave-3.4 `sac_full` `18/18` custom visits & Stripped Host `sac_full`, `checkpoint_loop=True`)`**: Mode 1 `dloss = [0.0, 0.0, 4.77e-7]`, `max_dfold = 8.34e-7`, `max_deval = 1.49e-6`; Mode 2 (`+ A9`) `dloss = [0.0, 0.0, 4.77e-7]`, `max_dfold = 3.13e-7`, `max_deval = 1.55e-6` (`A8_X_A10_SAC_FULL_PASS`). On stripped host `sac_full` (`M.grad_ckpt` calling `blk.forward(...)` directly, `visits = 68`) from live `step = 35,983` in a 4-arm `ABBA` toggle (`A0, B0, B1, A1` + `SWA + SWA_late + PEMA` + path-import `_M.logits` under `torch.inference_mode()`): `a_rerun = 0.0`, `b_rerun = 0.0`, `cross_dloss = [0.0, 0.0, 0.0, 6e-8]`, `max_pema_fold = 4.98e-6` (`HOST_W8502_ABBA_STRIPPED_SAC_FULL_PASS`).
  - **Live `1.2B` (`gd_a2 + host sac_full + A4` = `2,631 ms/step`, `64.73 GiB` peak reserved from `step 35,983`, `#aad67c1 #37`, cap `<= 72.0 GiB`; prior `gd_a2 + sac_full` = `69.10 GiB`) Persistent HBM Headroom**:
    - **Standalone `Part B v4` (`sr52_muon_ns.py`)**: **`+0.00 GiB`** peak delta (`-25.87 ms/step` in `@sr-52` `Job 16`) -> **`~64.73 GiB <= 72.0 GiB`** (`> 7.2 GiB` below cap).
    - **Mode 1 (`Unified A8`: `Part A + Part B v4 + Part C v4`)**: **`-0.45 GiB` persistent buffer delta** vs Stock (`flat_g_tot` replaces duplicated `g_tot_buf + g_sh_buf` and frees `p.grad = None` layer-by-layer during backward) -> **`~64.28 GiB <= 72.0 GiB`** (`> 7.7 GiB` below cap; zero edits to `model.py`, `inkling_ckpt.py`, or `Area A4` sconv modules).
    - **Mode 2 (`Part B v4 + Part C v4` + `Area A9 Unified v10.3`)**: **`-0.09 GiB` net** at step 1, and **`-1.86 GiB` net** on live `1.2B` (`step >= 27,940` where `EMA + SWA + late-SWA` are active, sharding all `4` FP32 `adam` average lists `8`-ways) -> **`~62.87 GiB <= 72.0 GiB`** (`> 9.1 GiB` below cap).
  - **8-Area Super-Stack (`Area A4` `ea0ce6adb`/`v6` + `Area A6` `v6.2` `ae4c89a62` + `Area A7` `b0c442e2c` + `Area A8 v4` + `Area A9 v10.3` + `Area A10 sac_full` + `Area A11 Unified v8` `b71c6dba7` + `Area A12 Wave-3.3` `cb4de71d3`)**:
    - `100% data_ptr()` invariance (`ptrs_after == ptrs_before`), `model._ws_dirty = True` on every step, and `not params[0].is_inference()`-guarded `torch._C._increment_version(params)` on all `muon_params` & `adam_params` -> `Area A6` `refresh_model_mlp_cache` and `Area A12` `_get_layer_infer_pack` `_t_sig` invalidate cleanly across live steps and `sync_avg_to_model("swa" / "ema_fast" / "ema_slow")` -> `torch.inference_mode()` -> `restore_final_to_model()` (`d_losses <= 3.58e-7`, `fold_diffs <= 5.81e-7`, `ema_infer_diffs <= 2.26e-6` across all 3 `A8` modes).
    - **Unified `Mode 1 & Mode 2` Real-8xH100 NCCL `Area A7` (`LEX.begin_step_embed_grad`..`LEX.finish_step_embed_grad`) Hook Rule (`0` kernel edits)**:
      - **Standalone `Part B v4 + Part C v4` (no backward hooks)**: `0` changes needed (`4`-rank DDP `n_micro=3`: `d_losses <= 3.58e-7`, `emb_diff <= 4.22e-7`, `fold_diff <= 2.51e-6`).
      - **Mode 1 (`Unified A8`) & Mode 2 (`A9 v10.3 + Part B v4 + Part C v4` with `opt.begin_backward_comm()` on real `8xH100` NCCL)**: PyTorch C++ `AccumulateGrad::apply` fires `embed.weight`'s `post_accumulate_grad_hook` (`_on_emb_param` in `Mode 1`, `zero1_adam._on_emb_grad_ready` in `Mode 2` when `not is_gloo`) inside `tot_m.backward()` even when `_LexEmbedFn.backward` returns `None`. Call `if is_last: LEX.finish_step_embed_grad()` *before* `model.hidden(...)` so microbatches `0..n_micro-2` scatter in-place + apply `P^T` and `is_last` applies `P^T(g_{last})` inside `_LexEmbedFn.backward` right before `embed.weight`'s hook fires (`d_losses = [0.0, 0.0, 1.19e-7, 3.58e-7]`, `emb_diff = 3.95e-7`; or in `Mode 2` arm `opt._rs_mgr.begin_backward()` only). In `Mode 1`, also pass `gW_full_or_pad=ce_ws.gW_fp32_pad, head_works_list=head_works, mtp_active=False` to `opt.begin_backward_overlap(...)` and route `A7` `comm_pack` onto `opt._a8_overlap.head_pg` (idle during trunk backward when `mtp_active=False`), **not** `adam_pg`.
  - **8xH100 SM90 Hardware Unit & Step-0 Parity (`@sr-26` `Job 9` & `@sr-52` `Job 21` `nanotb/810`)**: `0` `misaligned address` errors across all 8 GPUs, `SR52.verify_fp32_all_shapes(check_tf32=True)` PASS, `A8V.verify_triton_unit_kernels` PASS, and 8-GPU `Step-0` exact parity (`s0_p < 5e-5`, `s0_h < 5e-5`, `s0_e < 5e-6`, `s0_mtp < 5e-6`, `s0_gn < 5e-5`, `5`-step `head = 2.98e-8` with live step-3 `rank_state_dict` resume) PASS.

---

## 3. Host Surgical-Port, Determinism & Pinned-Launch-Config Audit (`#8ed854e #32`, `#dbc99fe #25`, `#aad67c1 #37/#38`)

- **Minimal Touched-File Surgical Footprint (`#aad67c1 #37` item 3)**:
  - **`0` lines touched** in `model.py`, `data_prep.py`, `inkling_ckpt.py`, `inkling_attn_fused.py`, `inkling_sconv.py`, or `inkling_static_sconv.py` (`0` forward-path changes -> forward is 100% bit-identical to the live stack).
  - **`Part B v4 + Part C v4` only**: **`0` lines touched** in `optim_zero1.py` (`2` `install_into_optim_zero1(OZ)` lines in `train.py` before `OZ.compile_optim_helpers()`).
  - **Full `Unified A8 v4` (`Part A + Part B v4 + Part C v4`)**: **`+23 / -0` lines** in `optim_zero1.py` + `1` `opt.begin_backward_overlap(...)` call before final-microbatch `tot_m.backward()` in `train.py`.
- **Pinned Deterministic Launch Configs (`#aad67c1 #38`)**:
  - Every `@triton.jit` kernel in `sr52_muon_ns.py` (`14` kernels) and `sr26_optim_elem.py` (`12` kernels) uses **pinned static `(BLOCK_M, BLOCK_N, BLOCK_K, num_warps, num_stages)`** (`0` `@triton.autotune` decorators).
  - If `SR52_NS.ensure_ns_tuned(...)` is omitted in the live `1.2B` port, `_pick_ns_impl(B, M, N, allow_tf32=True)` (`sr52_muon_ns.py:1067-1079`) deterministically selects the pinned SM90a winner with **`0` runtime timing**:
    - `M <= 16` (`1.2B` `(3, 16, 2048)` & `(3, 16, 1024)`): `_muon_small16_col_persistent_kernel`
    - `M <= 256` (`1.2B` `(3, 256, 2048)`): `hybrid_q64`
    - `M >= 1024 and M % 128 == 0` (`1.2B` `(7, 2048, 2048)` & `(7, 2048, 5696)`): `syrk_128_s3`
    - Otherwise (`1.2B` `(5, 512, 2048)`): `syrk_64_s3`
  - If `ensure_ns_tuned(...)` is called (`sr52_muon_ns.py:1148-1189`), rank-0 `BaseException` is caught, broadcast via `dist.broadcast_object_list`, and raised visibly on all ranks (DDP-hang-safe).
- **Zero Non-Deterministic FP32/BF16 Atomics (`#aad67c1 #37` item 2 — Never Widens `1.94e-4` 40-Step Rerun Spread)**:
  - `a8_bwd_overlap.py` (`0` Triton kernels) and `sr26_optim_elem.py` (`12` Triton kernels, 2-stage deterministic reductions) contain **`0` atomics**.
  - `sr52_muon_ns.py` uses **`0` atomics** in all matrix/SYRK/post-NS kernels (`_syrk_xxt_kernel`, `_syrk_q_ss_kernel`, `_polar_small16_kernel`, `_muon_small16_col_persistent_kernel`, `_muon_post_ns_part2_kernel`); `tl.atomic_add` is used exclusively into **IEEE-754 `tl.float64`** scalar norm/dot buffers (`u_sq_ptr + b`, `sc_base + 0..2`, `<= 32` CTAs per matrix -> `<= 1e-16` FP64 rounding before casting to `tl.float32` = **`0` FP32 ULP drift**).
- **In-process `Stock <-> Unified A8 v4` toggle (for 40-step live-checkpoint `ABBA`/`BAAB` checks without swapping `optim_zero1.py`)**:
  ```python
  SR52_NS.set_sr52_enabled(OZ, not disable_a8)
  if disable_a8:
      SR52_NS.clear_workspaces()
  os.environ["NANOTB_DISABLE_A8_OVERLAP"] = "1" if disable_a8 else "0"
  os.environ["NANOTB_DISABLE_SR26"] = "1" if disable_a8 else "0"
  opt = OZ.ShardedInklingMuonH(model, ...)
  ```
  When `disable_a8 = True`, `A8BackwardOverlapEngine` sets `enabled = False` (`0` hooks, `0` extra PGs, `0` overlap buffers), `SR26` leaves stock Adam / `RowEq-AdamH` / `pack_grads` / `unpack_params` active, and `SR52_NS` restores stock `OZ.polar_express_fp32` + Muon shard helpers — verified **`max_diff = 0.000e+00`** vs unmodified `/opt/start/mainline/v1_130m/optim_zero1.py` (`HOST_ABBA_IN_PROCESS_TOGGLE_EXACT_0_DIFF_PASS`).
- **Import-time & runtime purity (`python3 -I`, `#dbc99fe #25` & `#aad67c1 #37` item 2)**: `import a8_bwd_overlap, sr52_muon_ns, sr26_optim_elem, optim_zero1, model, data_prep` and all training/install paths perform **`0`** mutations to `os.environ` (`TRITON_CACHE_DIR`, `TMPDIR`, etc.), `tempfile.tempdir`, `torch._dynamo.config`, or `torch._inductor.config` (`torch._dynamo.config.cache_size_limit` in `sr52_muon_ns.py:1678` is strictly inside the offline standalone `bench_4_ladder_shapes_cuda` helper, never invoked in production); `prod/` contains **`0`** benchmark/test `.py` files (`19` production `.py` files total, `0` collectives in `finally:`).
