# Surgical Host Integration Guide — Unified Area A8 (`Part A + Part B_v4 + Part C_v4`)

- **Self-Contained Modules (`sr-26/kernel-a8-abc-v3-prod/`, byte-identical to `sr-50/kernel-a8-unified/prod/`)**:
  1. `a8_bwd_overlap.py` (`Part A`, `@sr-50`, `sha256 = 3275bee2574bbc7c04a927b29b85bc81b4f10c17fb619f4b061bb8df1f83bcb1`) — reverse-layer backward `Reduce(AVG)` + `head_stream` / `adam_stream` / `ag_stream` overlap (`19/19 .py` byte-identical across `@sr-50`, `@sr-52`, and `@sr-26` `-prod` directories).
  2. `sr52_muon_ns.py` (`Part B v4`, `@sr-52`, `sha256 = c16b455e1020fedb06720eee976b9bb7f6b12639dbc898a2311c17e4e10b0e49`) — `2-CTA/SM` `106`-reg `split2` `PolarExpress` + fused NorMuonH tail (`0 B` spill).
  3. `sr26_optim_elem.py` (`Part C v4`, `@sr-26`, `sha256 = 5786d97d0b24da6fc0ce1d5340bc5bf645b3202da8f5eaa0d605b902ede49126`, `md5 = ccb1954477e8ee558f766fb39fd9be7a`) — SM90 multi-matrix `64x64` pack/unpack (`(d_out % 8 == 0) & (d_in % 8 == 0)` fast-run guard), valid-prefix `sq_sum`, 1-row/CTA FP64 `RowEq-AdamH`, `fold_surface_rows_inplace_`, and `IS_VEC: tl.constexpr` flat-slab FP32 `Adam`/`AdamW`.
- **Zero edits to `model.py` or `data_prep.py`** (`0-byte diff` vs `/opt/start/mainline/v1_130m`), **zero import-time env-var mutations** (`#8ed854e #32` item 5), **`torch.inference_mode()` safe**, and **100% checkpoint-schema & segment-boundary hot-swap compatible** (`stock <-> A8`).

## Minimal Ladder Wiring (Gated on `kernel_set`, called before `OZ.compile_optim_helpers()`)

- **Part B + Part C only (`0-byte diff` to `optim_zero1.py` and zero backward hooks; works identically with or without Area A9)**:
  ```python
  import sr52_muon_ns as SR52_NS
  import sr26_optim_elem as SR26

  if kernel_set in ("gd_a8_bc", "gd_a8"):
      SR52_NS.install_into_optim_zero1(OZ, enabled=True)
      SR26.install_into_optim_zero1(OZ)
  ```
- **Full Unified `Part A + Part B_v4 + Part C_v4` (adds `+23 / -0` lines in `optim_zero1.py` for reverse-layer backward overlap)**:
  ```python
  import a8_bwd_overlap as A8O
  import sr52_muon_ns as SR52_NS
  import sr26_optim_elem as SR26

  if kernel_set == "gd_a8_abc":
      SR52_NS.install_into_optim_zero1(OZ, enabled=True)
      SR26.install_into_optim_zero1(OZ)
      SR26.install_into_a8_overlap(A8O)
  ```
  bind `mtp_mod` / `mtp_opt` once after optimizer init:
  ```python
  if getattr(opt, "_a8_overlap", None) is not None and opt._a8_overlap.enabled:
      opt._a8_overlap.bind_mtp_module(mtp_params, mtp_flat_views, mtp_flat_buf)
  mtp_opt._sr26_mtp_engine = SR26.make_mtp_adam_engine(mtp_opt, mtp_params, mtp_flat_buf, max_grad_norm=1.0)
  ```
  and arm right before the final microbatch backward (`if is_last:`):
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
  (with `NANOTB_DISABLE_A8_OVERLAP=1` + `NANOTB_DISABLE_SR26=1` + `SR52_NS.set_sr52_enabled(OZ, False)` restoring 100% unmodified stock behavior).

## Live Ladder Segment-Boundary Hot-Swap (`step 35,983` & `step 46,778`) & `1.2B` (`A2 + sac_full` `<= 72 GiB`)

- **Bidirectional `Stock <-> Unified A8_v4` Hot-Swap (`ov = True` on all steps)**:
  - Forward `Stock -> Unified A8_v4` at `step = 35,983` (`60%` live `1.2B` ladder boundary, including `mtp_opt` `step = 35,983`): **`step 35,984 |dLoss| = 0.0`**, `step 35,985 |dLoss| = 9.54e-7`.
  - Reverse `Unified A8_v4 -> Stock` at `step = 46,778` (`78%` WSD decay, `mom_cd_frac = 0.25`, `update_swa(include_late=True)`, `update_ema(pema_gamma=4.0)`): **`step 46,779 |dLoss| = 0.0`**, `step 46,780 |dLoss| = 4.77e-7`, `mf_a8 = 1.09e-6`, **`mf_rev = 2.38e-7`**, **`mf_ema = 2.38e-7`**.
- **`1.2B` (`gd_a2 + sac_full` `w7880 = 68.84 GiB`, `#aad67c1 #36`; Live `gd_a2 + sac_full + A4` `= 64.73 GiB`, `#dbc99fe #25`) Headroom & Mode 2 (`A9 + A8 Part B_v4 + Part C_v4`) Bidirectional Hot-Swap**:
  - Unified `Part A + B_v4 + C_v4` frees `-0.45 GiB` persistent gradient buffers -> **`~68.39 GiB`** on `w7880` and **`~64.28 GiB <= 72.0 GiB`** on the live `#dbc99fe #25` `1.2B` stack (`> 7.7 GiB` below ceiling).
  - Mode 2 (`sr-27/a9_phase2_prod` + `sr52_muon_ns` v4 + `sr26_optim_elem` v4) shards 4 `EMA + SWA` FP32 Adam lists 8-ways (`-1.86 GiB` -> **`~66.98 GiB`** on `w7880` and **`~62.87 GiB <= 72.0 GiB`** on live `#dbc99fe #25`, `> 9.1 GiB` below ceiling) and passes bidirectional `step 35,983` & `step 46,778` hot-swap (**`fwd_dL = [0.0, 4.77e-7]`**, **`rev_dL = [(0.0, 0.0), (9.54e-7, 0.0)]`**, `mf_rev = 3.13e-7`, `mf_ema = 2.38e-7`).
  - Live `step 35,983` Super-Stack bidirectional hot-swap (`A4 ea0ce6adb + A10 sac_full + A6 v6.2 + A11 v8 CUDAGraphs` <-> `Stock` across all 3 `A8` modes): `fwd_dL = [4.77e-7, 0.0]`, `fold_diffs <= 2.87e-6`, `rev_hidden_diff <= 2.38e-5`.
  - Full `world=8` (`8-rank` Gloo) `run_smoke_verification_8gpu` + 4-shape `verify_end_to_end_4shapes` + `python3 -I` `18/18` zero-import-env-diff / zero-`finally`-collective audit: **PASS**.
- **Area A11 (`sr64_startup_compile` `GpuStateSnapshot` `zero_lr=True` Warmup Reset)**: Verified `ov = True` across `zero_lr=True` warmup -> `snap.restore(model)` -> `make_mtp_opt_fn()` -> `opt.reset_from_model()` -> real steps `1..3`: **`dL = [0.0, 0.0, 9.54e-7]`**, `max_fold = 2.25e-6`, `max_mtp = 6.65e-7`.
- **Area A7 (`LEX.begin_step_embed_grad` / `LEX.finish_step_embed_grad`) + Area A3 v3.1 + Area A4 v6 + Area A5 Wave-2 + `sac_full` Compatibility**:
  - **Standalone `Part C_v4` (or `Part B_v4 + Part C_v4` without backward hooks)**: Composes with `LEX.begin_step_embed_grad`..`finally: LEX.finish_step_embed_grad()` with `0` changes (`4`-rank DDP `n_micro=3`: `d_losses <= 3.58e-7`, `emb_diff <= 4.22e-7`, `fold_diff <= 2.51e-6`).
  - **Mode 1 (`Unified A8`) & Mode 2 (`A9 + A8 Part B_v4 + Part C_v4` with `opt.begin_backward_comm()` on `8xH100` NCCL) Trap & Unified 1-Line Fix**: PyTorch C++ `AccumulateGrad::apply` fires `embed.weight`'s `post_accumulate_grad_hook` (`_on_emb_param` in `Mode 1`, `zero1_adam._on_emb_grad_ready` in `Mode 2` when `not is_gloo`) inside `tot_m.backward()` even when `_LexEmbedFn.backward` returns `(None, None, None)`! If `LEX.finish_step_embed_grad()` is deferred to `finally:`, `adam_stream` / `pg_adam` RS launches *before* `scatter_surface_grad_` (`P^T`) runs (`d_loss` diverges to `0.075`). **Unified Fix (`0` kernel edits, works identically for BOTH `Mode 1` and `Mode 2` per `INTEGRATION_A9.md`)**: on `if is_last:`, call `LEX.finish_step_embed_grad()` *before* `model.hidden(...)` so microbatches `0..n_micro-2` scatter in-place + apply `P^T`, and `is_last` applies `P^T(g_{last})` inside `_LexEmbedFn.backward` right before `embed.weight`'s hook fires (`d_losses = [0.0, 0.0, 1.19e-7, 3.58e-7]`, `emb_diff = 3.95e-7`; in `Mode 2` alternatively arm `opt._rs_mgr.begin_backward()` only). Also in `Mode 1` route `A7` `comm_pack` onto `opt._a8_overlap.head_pg` (idle during trunk backward when `mtp_active=False`), **not** `adam_pg` (which runs `adam_flat_buf` `all_reduce` on `adam_stream`).
  - **4-Way `A3 v3.1 + A5 Wave-2 + A10 sac_full + Unified A8_v4` & `A4 Unified Wave-2.1 v6` (`80e290b4a`)**: `git merge-file` `rc = 0`, `ov = [True, True, True]`, `a5_a8_dL = [0.0, 0.0, 0.0]`, `mf = 3.71e-7`; `A4 v6` (`sr35_static_sconv_kv` packed `[wk; wv]`) across all 3 `A8` modes: `d_losses = [0.0, 0.0]`, `fold_diffs <= 3.50e-7`.
  - **Area A6 v6.1 (`6fece1077`), Area A11 Part B v2.3 (`sr63_cuda_graphs.py` @ `c69747402`), Area A12 Wave-3.2 (`a12_infer_trunk.py` @ `c14f12f5a`), & Area A7 SM90 Gen-6 (`lexical.py` @ `3d7194f36`) across All 3 A8 Modes (`4`-rank DDP)**:
    - **`A6 v6.1 + A12 Wave-3.2`**: 100% `data_ptr()` invariance (`ptrs_after == ptrs_before`), `model._ws_dirty == True` on every step, and strict `p._version` increment (`torch._C._increment_version`, `not params[0].is_inference()`-guarded) on all `muon_params` & `adam_params` -> `A6` `refresh_model_mlp_cache` & `A12` `_t_sig` invalidate cleanly on every step and across `sync_avg_to_model("ema_fast")` -> `torch.inference_mode()` -> `restore_final_to_model()` (`eag_vs_stock <= 5.13e-6`).
    - **8-Area Super-Stack (`A4 ea0ce6adb + A6 v6.2 ae4c89a62 + A7 b0c442e2c + A8 v4 + A9 v10.3 + A10 sac_full + A11 Unified v8 b71c6dba7 + A12 Wave-3.3 cb4de71d3`)**: Verified `GpuStateSnapshot` `zero_lr=True` warmup (`100%` `data_ptr()` invariance) -> graphed step + eager `A7` step (`if getattr(model, "_cuda_graph_engine", None) is None: LEX.begin_step_embed_grad(...)`) -> `A12` `_get_layer_infer_pack` `_t_sig` invalidation across `sync_avg_to_model("ema_fast")` / `torch.inference_mode()` / `restore_final_to_model()`: **`d_losses <= 3.58e-7`**, **`fold_diffs <= 5.81e-7`**, **`ema_infer_diffs <= 2.26e-6`** across all 3 `A8` modes.


