# Area A7 (`#90c1a4b`) Surgical Drop-In Integration Guide (`True Gen-16`: Part 1 Gen-13 + Part 2 SM90 Gen-5 + Part 3 SM90 Gen-3 `v14`)

## 1. Clean Rule-15 Drop-In Files (`origin/sr-25/kernel-a7-part3-mtp`, dir `sr-25/kernel-a7-merged/`)

All four ladder shapes (`130M`, `300M`, `520M`, `1.2B`, `qk_l2_clip = 16.0`), exact FP32/BF16 math, `torch.inference_mode()` safe, zero touched lines in `model.py`, checkpoint-key invariant (`embed.weight`, `lm_head.weight`, `mtp.*`):

| File | Owner (Rule 13) | Generation & `sha256` | Role |
|---|---|---|---|
| `cuda_kernels.py` | `@sr-47` | Gen-13 (`71daaf668774c5262b55afac14948ca2eec96c4283409f337121d6bb3e21b538`) | Zero-spill SM90 `reg1024`/`smem256` `FusedDenseBF16CE`, `out_dtype=fp32` Hopper `addmm`, cross-micro `gW_fp32_pad`, `FusedBatchedMTPDenseBF16CE`, `unit_grad_out=True`, `ws.world > 1` DDP guard |
| `lexical.py` | `@sr-48` | SM90 Gen-5 (`09ebbc62747eddf1f7ce11530328666e4dc3407d80bfc4423adf41099e84e9df`) | `100%` `LDG.E.128`/`STG.E.128` + `MLP=4` `DualSurface` `embed`/compose/fold, `BLOCK_D=1024` + `ATOMG.E.ADD.F32x4` sorted `embed` bwd, zero-split `BLOCK_D=512` CSR `scatter_surface_grad_`, cross-micro `begin/finish_step_embed_grad` (`0.0 ULP`) |
| `mtp_kernels.py` | `@sr-25` | SM90 Gen-3 `v14` (`7d33f6316a47a11bc77abe3eb0d3fc19dca41e6efbcb7cec3ba3826a6d405263`) | **44 zero-spill SM90 NVRTC kernels**: 2-stage tile-parallel `doc_boundaries` (`defer_doc_sync=True`), batched `2*n_micro` `topk` (`rng_bit_exact=True`), multi-CTA `gather_mtp_sel_parallel_kernel`, single-alloc `MTPForkGather`, `FusedDualMTPHorizonOp` (`horizon_heads_dual_forward` + co-located `w_proj_both` `bmm` + `comm_pack` NVLink `all_reduce` overlap), vectorized `FusedMTPAdamW(..., zero_grad_after_step=True)` |
| `train.py` | Shared (`sr-25/kernel-a7-merged/train.py`) | Clean Rule-15 (`5400 s` budget, `0` benchmark files/flags) | Wires `StepMTPPrepWorkspace`, `LEX.begin/finish_step_embed_grad`, 1-shot detached `LEX.embed` MTP gather, `FusedBatchedMTPDenseBF16CE`, `comm_pack`, and `FusedMTPAdamW` |

## 2. Phase-2 Cross-Area Wiring (`A1–A12`)

- **`A1–A6` & `A12`**: Zero overlapping files (`model.hidden()` / `model.py` untouched; verified `0.0` causal & `grad_modes` diff across all 4 ladder shapes `V=32,768` composed with `sr-65/a12-w3-prod@ea28a69c5`, which also inherits SM90 Gen-5 `LEX.embed` / `LEX.compose_vocab` inside `inference_mode`). Keep `CUDA_CACHE_PATH` on node-local `/tmp` for NVRTC while sharing `TRITON_CACHE_DIR` across ranks.
- **`A10` (`sr-42` / `sr-43` / `sr-59` Wave-3 `sac_mm` / `sac_full`)**: Zero overlapping files (`inkling_ckpt.py` untouched). `MK.FusedMTPAdamW.__init__` eagerly pre-allocates `exp_avg_flat`, `exp_avg_sq_flat`, and the dual-horizon BF16 caches before step 1 — eliminating the `+0.72..0.96 GiB` lazy step-1 `mtp_opt` HBM jump during `A10` pre-step-1 HBM probing — while `A7` reduces `1.2B` peak HBM by `-550+ MiB` (`alloc_wgrad=False` on `FusedBatchedMTPDenseBF16CE` + single-alloc `MTPForkGather`).
- **`A8` (`sr-50/kernel-a8-unified`) — verified `0.0` 2-rank DDP parity (`embed`, `P_sh`, `mtp`)**:
  - Pass `gW_full_or_pad=ce_ws.gW_fp32_pad, head_works_list=head_works, mtp_active=False` to `opt.begin_backward_overlap(...)` (since `FusedDenseBF16CE.forward` accumulates multi-micro `gW` inside `ce_ws.gW_fp32_pad` and launches `head_works` before `tot_m.backward()`).
  - When `LEX.begin_step_embed_grad(model.embed.weight, model.surface_rows)` is active across microbatches, `_LexEmbedFn.backward` scatters directly into `opt._adam_flat_views[0]` and returns `(None, None, None)` so `scatter_surface_grad_` runs once inside `LEX.finish_step_embed_grad()`. Immediately after `LEX.finish_step_embed_grad()` (or automatically inside `A8.finish_step()`'s `_drain_unlaunched_hooks_before_finish`), call `if getattr(opt, "_a8_overlap", None) is not None and opt._a8_overlap.enabled: opt._a8_overlap._on_emb_param(model.embed.weight, opt._adam_flat_views[0])` to launch `adam_stream` (`all_reduce` + AdamW) before `opt.step(...)`.
  - Route MTP gradient reduction via `comm_pack=(mtp_flat_buf, mtp_works, getattr(opt, "pg_ctrl", None) or getattr(getattr(opt, "_a8_overlap", None), "adam_pg", None))` and step MTP via `fused_mtp_opt.clip_and_step(mtp_lr_cur, zero_grad_after_step=True)` (initializing `fused_mtp_opt = MK.FusedMTPAdamW(mtp_mod, mtp_params, mtp_flat_buf, mtp_opt)`).
- **`A9` (`sr-27/kernel-a9-ag-overlap`) — verified `0.0` 2-rank DDP parity (`embed`, `P_sh`, `mtp`)**:
  - `comm_pack` automatically routes async `dist.all_reduce(mtp_flat_buf, AVG)` onto `getattr(opt, "pg_ctrl", None)` during `model.hidden.backward()`, so pass `aux_ar_buf=None` to `opt.step(...)`.
  - `LEX.begin/finish_step_embed_grad` composes seamlessly with `ZeRO1AdamController.launch_remaining_rs()` (`if not self._emb_rs_launched:`), and sampling `W_det = opt.head_act.detach()` after `model.hidden()` joins `Part B` `Head-Last` `all_gather`.
- **`A11` (`sr-62` / `sr-63` / `sr-64`)**:
  - `StepMTPPrepWorkspace.prepare_step(...)` detects `ids_bl._a11_micro_cu_mx` and passes `(cu, mx)` (including `cu._a11_preseed`) through by object identity with `0` host syncs.
  - During `GraphedTrunkEngine` capture (`st.bwd_calls == 0`), `LEX.finish_step_embed_grad()` is an `O(1)` no-op.
