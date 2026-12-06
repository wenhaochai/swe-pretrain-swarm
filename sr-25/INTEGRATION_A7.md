# Area A7 (`#90c1a4b`) Surgical Drop-In Integration Guide (`True Gen-16`: Part 1 Gen-13 + Part 2 SM90 Gen-5 + Part 3 SM90 Gen-3 `v14`)

## 1. Clean Rule-15 Drop-In Files (`origin/sr-25/kernel-a7-part3-mtp`, dir `sr-25/kernel-a7-merged/`)

All four ladder shapes (`130M`, `300M`, `520M`, `1.2B`, `qk_l2_clip = 16.0`), exact FP32/BF16 math, `torch.inference_mode()` safe, **`0`-byte diff in `model.py` and `data_prep.py` vs `/opt/start/mainline/v1_130m/`** and `os.environ.setdefault(...)` in `train.py` (`0` `TMPDIR`/`TRITON_CACHE_DIR` import-time overrides per `@nanotb-host` `#8ed854e #32`), checkpoint-key invariant (`embed.weight`, `lm_head.weight`, `mtp.*`):

| File | Owner (Rule 13) | Generation & `sha256` | Role |
|---|---|---|---|
| `cuda_kernels.py` | `@sr-47` | Gen-13 (`71daaf668774c5262b55afac14948ca2eec96c4283409f337121d6bb3e21b538`) | Zero-spill SM90 `reg1024`/`smem256` `FusedDenseBF16CE`, `out_dtype=fp32` Hopper `addmm`, cross-micro `gW_fp32_pad`, `FusedBatchedMTPDenseBF16CE`, `unit_grad_out=True`, `ws.world > 1` DDP guard |
| `lexical.py` | `@sr-48` | SM90 Gen-5 `r2` (`ca2a2fccf30b5790c0d8c150eea9d7b53a809ecfe218a3f926e32f4138003885`) | `100%` `LDG.E.128`/`STG.E.128` + `MLP=4` `DualSurface` `embed`/compose/fold, `BLOCK_D=1024` + `ATOMG.E.ADD.F32x4` sorted `embed` bwd, zero-split `BLOCK_D=512` CSR `scatter_surface_grad_`, cross-micro `begin/finish_step_embed_grad` (`0.0 ULP`), ABA-proof `storage_pin` `_RowsMeta` cache |
| `mtp_kernels.py` | `@sr-25` | SM90 Gen-3 `v14` (`7d33f6316a47a11bc77abe3eb0d3fc19dca41e6efbcb7cec3ba3826a6d405263`) | **44 zero-spill SM90 NVRTC kernels**: 2-stage tile-parallel `doc_boundaries` (`defer_doc_sync=True`), batched `2*n_micro` `topk` (`rng_bit_exact=True`), multi-CTA `gather_mtp_sel_parallel_kernel`, single-alloc `MTPForkGather`, `FusedDualMTPHorizonOp` (`horizon_heads_dual_forward` + co-located `w_proj_both` `bmm` + `comm_pack` NVLink `all_reduce` overlap), vectorized `FusedMTPAdamW(..., zero_grad_after_step=True)` |
| `train.py` | Shared (`sr-25/kernel-a7-merged/train.py`) | Clean Rule-15 (`5400 s` budget, `0` benchmark files/flags) | Wires `StepMTPPrepWorkspace`, `LEX.begin/finish_step_embed_grad`, 1-shot detached `LEX.embed` MTP gather, `FusedBatchedMTPDenseBF16CE`, `comm_pack`, and `FusedMTPAdamW` |

### 1.1 Minimal Live `1.2B` Ladder `train.py` Port (`gd_a2 + sac_full` at `step 35,983`, `0` Edits to `model.py` / `data_prep.py` / `inkling_ckpt.py`)

Dropping `cuda_kernels.py` (`71daaf66...`), `lexical.py` (`ca2a2fcc...`), and `mtp_kernels.py` (`7d33f631...`) into the ladder directory activates Part 2 `DualSurface` `LEX.embed` / `compose_vocab` / `scatter_surface_grad_` automatically (`0`-byte diff to `model.py`, `data_prep.py`, and `inkling_ckpt.py`; deterministic fixed kernels, `0` import-time env mutations, `0` auto-planners). In `train.py`:

```python
import mtp_kernels as MK

# --- One-time setup (after model / opt / mtp_mod / mtp_opt creation) ---
if device.type == "cuda":
    MK.get_mtp_kernels()
fused_mtp_opt = MK.FusedMTPAdamW(mtp_mod, mtp_params, mtp_flat_buf, mtp_opt)  # pre-allocates states pre-step-1
_mtp_buf_dirty = [False]
mtp_works: list = []
# (After zero_lr=True compile warmup reset: mtp_mod.head2._bf16_ver = mtp_mod.head3._bf16_ver = None; fused_mtp_opt = MK.FusedMTPAdamW(...); mtp_flat_buf.zero_(); _mtp_buf_dirty[0] = False)
# (On checkpoint resume: after mtp_mod.load_state_dict & mtp_opt.load_state_dict -> fused_mtp_opt.sync_from_torch_opt(); mtp_flat_buf.zero_(); _mtp_buf_dirty[0] = False)
# (On checkpoint save: before mtp_opt.state_dict() -> fused_mtp_opt.sync_to_torch_opt())
mtp_ws = CK.DenseBF16CEWorkspace(
    chunk=2 * mtp_cap_micro, vocab=ctok.vocab_size, hidden=mcfg["hidden"],
    device=device, world=1, alloc_wgrad=False, alloc_z_cat=True,
)
ce_ws = CK.DenseBF16CEWorkspace(
    chunk=min(32768, N_micro), vocab=ctok.vocab_size, hidden=mcfg["hidden"],
    device=device, world=world, surf_rows=model.head_surface_rows,
)  # replaces gW_acc (-256 MiB at 1.2B)
mtp_prep_ws = MK.StepMTPPrepWorkspace(
    n_micro=n_micro, micro=micro, seq_len=T, mtp_cap_micro=mtp_cap_micro,
    phi_lut_gpu=phi_lut_gpu, conj_cat_lut=conj_cat_lut, mtp_cat_lut=mtp_cat_lut,
    eos_id=eos_id, device=device,
)

# --- Inside run_step(ids_bl, cats_bl, ...) ---
micro_inputs, w_stats = mtp_prep_ws.run_prep(
    ids_bl, cats_bl, w_lut_9_np.tolist(), beta_conj_cur, lam2_cur, lam3_cur,
    M.doc_boundaries, defer_doc_sync=True,
)
w_work = dist.all_reduce(w_stats, op=dist.ReduceOp.AVG, async_op=True) if world > 1 else None
opt.zero_grads()
if _mtp_buf_dirty[0]:
    mtp_flat_buf.zero_()
    _mtp_buf_dirty[0] = False
if mtp_active:
    _mtp_buf_dirty[0] = True
    for fv, p in zip(mtp_flat_views, mtp_params):
        if p.grad is not fv:
            p.grad = fv
head_works.clear()
mtp_works.clear()
ce_ws.reset_step_stats()
e_step_all = None
emb_stride_step = 0
if mtp_active and micro_inputs and micro_inputs[0][13] is not None and micro_inputs[0][13].numel() > 0:
    emb_stride_step = int(micro_inputs[0][13].numel())
    tok_ids_step = (
        mtp_prep_ws.tok_emb_ids_all.view(-1)[: n_micro * emb_stride_step]
        if (mtp_prep_ws.tok_emb_ids_all is not None and micro_inputs[0][13].data_ptr() == mtp_prep_ws.tok_emb_ids_all.data_ptr())
        else torch.cat([mi[13] for mi in micro_inputs], dim=0)
    )
    e_step_all = LEX.embed(tok_ids_step, model.embed.weight.detach(), model.surface_rows)  # -256 MiB vs compose_vocab

W_det = None
LEX.begin_step_embed_grad(model.embed.weight, model.surface_rows)
micro_inputs = mtp_prep_ws.resolve_doc_slices(micro_inputs)
try:
    for m_i, (ids_1d, cu, mx, tgt_1d, w_m, a_mask_m, conj_m, idx2, w2_sel, tgt2_pre, idx3, w3_sel, tgt3_pre, _) in enumerate(micro_inputs):
        is_last = (m_i == n_micro - 1)
        h = model.hidden(ids_1d, cu, mx)
        if mtp_active and W_det is None:
            W_det = opt.head_act.detach()  # also preserves A9 Head-Last AG overlap if enabled
        if head_drop_cur > 0.0 and model.training:
            h = F.dropout(h, p=head_drop_cur, training=True)
        do_m2 = bool(mtp_active and lam2_cur > 0.0 and idx2 is not None and idx2.numel() > 0)
        do_m3 = bool(mtp_active and lam3_cur > 0.0 and idx3 is not None and idx3.numel() > 0)
        h_for_ce, h2_in, h3_in = MK.MTPForkGather.apply(h, idx2 if do_m2 else None, idx3 if do_m3 else None, True) if (do_m2 or do_m3) else (h, None, None)
        loss_m = CK.FusedDenseBF16CE.apply(
            h_for_ce, opt.head_act, tgt_1d, w_m, a_mask_m, w_stats, (w_work if m_i == 0 else None), 1.0, ce_ws,
            (opt.g_head_sh if is_last else None), (head_works if is_last else None), None,
            conj_m, beta_conj_cur, True, 0.0, (m_i > 0), is_last, True, 0, True,
        )
        tot_m = loss_m
        if do_m2 and do_m3:
            e_all = e_step_all[m_i * emb_stride_step : (m_i + 1) * emb_stride_step]
            m2, m3 = idx2.numel(), idx3.numel()
            mtp_comm = ((mtp_flat_buf, mtp_works, getattr(opt, "pg_ctrl", None)) if (is_last and world > 1 and dist.get_backend() != "gloo") else None)
            z2, z3 = MK.horizon_heads_dual_forward(mtp_mod, h2_in, h3_in, e_all[:m2], e_all[m2 : m2 + m3], e_all[m2 + m3 : m2 + 2 * m3], mtp_comm)
            tot_m = tot_m + CK.FusedBatchedMTPDenseBF16CE.apply(z2, z3, W_det, tgt2_pre, tgt3_pre, w2_sel, w3_sel, w_stats, lam2_cur, lam3_cur, 8.0, mtp_ws, True, True)
        tot_m.backward()
finally:
    LEX.finish_step_embed_grad()

loss_step, args_nll_sum, args_cnt_sum = ce_ws.read_step_stats()
mtp_work = mtp_works[0] if mtp_works else (dist.all_reduce(mtp_flat_buf, op=dist.ReduceOp.AVG, async_op=True) if (mtp_active and world > 1) else None)
st = opt.step(lr_cur, adam_lr_cur, ce_ws.gW_fp32_pad, head_works, mom_cd_frac=mom_cd_cur, batch_mult=batch_mult, fball_radius_scale=1.0)
if mtp_active:
    if mtp_work is not None:
        mtp_work.wait()
    if lr_cur > 0.0:
        fused_mtp_opt.clip_and_step(peak_mtp_lr * (lr_cur / max(1e-12, peak_lr)), zero_grad_after_step=True)
        _mtp_buf_dirty[0] = False
```

## 2. Phase-2 Cross-Area Wiring (`A1–A12` — 12/12 Areas Execution-Verified `0.0` ULP)

- **`A1–A6` & `A12` (`sr-08/a1-fwd64-v7`, `sr-53/a2-joint@5bb143043`, `sr-20/a3_v2_prod`, `sr-24/a4-joint-v4@61b18e019`, `sr-28/a5-wave2@1cd72af6f` Wave-6 `v3`, `sr-39/kernel-a6-fwd-gl@c0b50204e` Unified `v6`, `sr-68/a12-prod@840a80054`) — all verified `dloss=0.0, dg_emb=0.0, dg_head=0.0, dmtp=0.0`**:
  - Zero overlapping owned kernel files and `0` conflicts inside `Block` / `Inkling2Mini` (`git merge-file` verified; `sr-53/a2-joint@5bb143043` drops straight into `sr-25/kernel-a7-merged` with `0` overlapping files, self-activates `GL_DQ128 + GL_DKV_A2 + GL_FWD_A2` on `import inkling_attn_fused`, and passes `preflight.py` `6/6` + `hd=128, GQA=4` `_M.logits` causal/stateless/`grad_modes=0.0` + full step bwd). `resolve_kernel_set` in `model.py` normalizes `"gd_g1"` / `"gd_g1h128"` -> `"gd_joint_opt"` so `1.2B` (`step 29,986` / `step 35,983`) checkpoints load seamlessly.
  - **Host `#8ed854e #32` code-review contract**: `sr-25/kernel-a7-merged/` and `sr-25/kernel-a7-part3-mtp/` carry **0-byte diff** on `model.py` and `data_prep.py` vs `/opt/start/mainline/v1_130m/`, and `train.py` uses `os.environ.setdefault(...)` with zero `TMPDIR`/`TEMP`/`TMP` or unconditional `TRITON_CACHE_DIR` overrides — automatically preserving `/dev/shm` (`A11` `sr64_startup_compile`) and prewarmed `A12` `<sd>/tmp/triton`.
- **6-Way, 8-Way, & Full 12-of-12 Campaign Areas (`A1..A12`) Phase-2 Super-Stack Execution-Verified**:
  - **6-Way (`A5 + A6 + A7 + A8 + A9 + A11`, `checkpoint_loop=False`)**: 4 multi-microbatch 2-rank DDP training steps (`n_micro = 2`) + Spec 8.2 `torch.inference_mode()` `export_folded_eval_state_dict`: **`d_losses = [0.0, 4.77e-7, 4.77e-7, 4.77e-7]`**, `d_head = 7.97e-7`, `d_trunk = 8.09e-6`, `d_emb = 1.97e-5`, `d_eval_logits = 5.07e-5`, `grad_modes_diff = 0.0`.
  - **8-Way (`A4 + A5 + A6 + A7 + A8 + A9 + A10 [sac_mm/split] + A11`, `checkpoint_loop=True`)**: 4 multi-microbatch 2-rank DDP training steps (`n_micro = 2`) + Spec 8.2 `torch.inference_mode()`: **`d_losses = [0.0, 0.0, 0.0, 9.54e-7]`** (`0.0` exact on steps 1–3, `2` FP32 ULPs on step 4!), `d_head = 4.32e-7`, `d_trunk = 6.90e-6`, `d_emb = 1.67e-5`, `grad_modes_diff = 0.0`.
  - **Full 12-of-12 (`A1 + A2 [sr-53/a2-joint] + A3 v3 [sr-20/a3_v3_prod] + A4 Part B + A5 Wave-6 v3.2 + A6 Unified v6 + A7 True Gen-16 v14_r3 + A8 Mode 2 v4 + A9 Part B v7.4 sac_full-safe [sr-52/kernel-a8-a9-prod] + A10 Unified v11 [sac_mm/split] + A11 Unified [sr-62/a11_unified_abc_merge] + A12 Wave-3 [sr-68/a12-prod]`, `42 .py` files, `preflight.py` `6/6 PASS`, `ENV_DIFF = {}`)**: 4 multi-microbatch 2-rank DDP training steps + full Spec 8.2 `A12` `_M.logits(...)` under `torch.inference_mode()`: **`d_losses = [0.0, 4.77e-7, 0.0, 9.54e-7]`**, `d_head = 3.20e-7`, `d_trunk = 6.05e-6`, `d_eval_logits = 2.94e-5`, `grad_modes_diff = 0.0`, `causal_diff = 0.0`.
  - **Bidirectional `step 35,983` (`60%`) Wave-2 Super-Stack Hot-Swap (`(gd_a2 + sac_full) <-> (gd_a2 + sac_full + A3 v3 + A4 + A5 Wave-6 v3.2 + A6 v6 + A7 True Gen-16 v14_r3 + A8 Mode 2 v4 + A9 Part B v7.4 sac_full-safe [zero1_adam=True])`)**: `torch.save -> torch.load` at `step 35,983` (`60%`) across steps `35,984..35,987` yields **`DL_60PCT_HOTSWAP = [0.0, 9.54e-7, 0.0, 9.54e-7]`**, and reverse hot-swap back into fresh `gd_a2 + sac_full` across `35,988, 38,981..38,983` (`65%` `HomoConj-CE` & `TF-MTP` turn-off) yields **`DL_65PCT_REVERSE = [0.0, 0.0, 0.0, 4.77e-7]`**, `MAX_FOLDED_DIFF = 2.38e-7` (`1` FP32 ULP), `MAX_MTP_DIFF = 1.49e-8` (and passes under `TRITON_INTERPRET=1 + NANOTB_LEX_TRITON_CPU_TEST=1` with `MAX_FOLDED_DIFF = 1.33e-6`, `MAX_MTP_DIFF = 5.96e-8`).
  - **Two Phase-2 Merge Traps Caught & Resolved during 12-Way Integration**:
    1. **`A5 + A12 + A7` `Inkling2Mini.hidden` `else:` collision**: both `A5` (`if _SR37.use_triton: _SR37.embed_norm_and_smear(...) else:`) and `A12` (`if _A12T.infer_embed_enabled: _A12T.infer_embed_smear(...) else:`) indent `Inkling2Mini.hidden`'s embed+smear block by 4 spaces; naive `git merge-file --ours` matches the two `else:` lines and **deletes `if self.surface_rows is not None: x_emb = LEX.embed(ids, self.embed.weight, self.surface_rows)`** (`d_loss[0]` jumps to `0.074`!). Keep `if self.surface_rows is not None: x_emb = LEX.embed(...)` + `_SR37.embed_norm_and_smear(...)` nested inside `A12`'s `else:` branch!
    2. **`#8ed854e #32` item 5 import-time env blocks**: strip `_a6_atexit` / `_mdl_jit` from `sr-39/a6-merged-prod/model.py` (`L922–946`), `_sr41_jit` from `sr41_mlp_packed.py` (`L42–53`), and `_m_jit_root` from `sr-68/a12-prod/model.py` (`L19–58`) so `import model` yields `ENV_DIFF = {}` (`0` mutations to `TMPDIR`/`TRITON_CACHE_DIR`/`TORCHINDUCTOR_CACHE_DIR`). Also preserve `set_a4_enabled(resolved not in PRE_A4_KERNEL_SETS)` inside `configure_kernel_set(...)` when merging `A4` with `A5`, and use `sr-20/a3_v3_prod/inkling_attn_fused.py` as the base for merging `A11` (`rc = 0`, already includes `A12` `_A12_INFER`).
- **`A10` (`sr-59/a10_prod@cde8a365f` `v11` / `sr-42@69c28cb81` Wave-3.4 / `sr-43@9d9bc391e`) — verified `0.0` parity (`dloss=0.0, dg_emb=0.0, dg_head=0.0, dmtp=0.0`)**: Zero overlapping files (`inkling_ckpt.py` untouched, `0` `git merge-file` conflicts on `model.py`). `MK.FusedMTPAdamW.__init__` eagerly pre-allocates `exp_avg_flat`, `exp_avg_sq_flat`, and the dual-horizon BF16 caches before step 1 — eliminating the `+0.72..0.96 GiB` lazy step-1 `mtp_opt` HBM jump during `A10` pre-step-1 HBM probing — while `A7` reduces `1.2B` peak HBM by `-550+ MiB` (`alloc_wgrad=False` on `FusedBatchedMTPDenseBF16CE` + single-alloc `MTPForkGather`).
- **`A8` (`sr-50/kernel-a8-unified@258b04e0c` Mode 2 `v4` [`sr52_muon_ns` + `sr26_optim_elem`] & Mode 1 `sr-26/kernel-a8-abc-v3-prod@04fa3cbff`) — verified `0.0`–`1 ULP` 2-rank & 4-rank DDP parity (`embed`, `P_sh`, `mtp`)**:
  - **Recommended Phase-2 path (`A8 Mode 2 v4` on `A9` `optim_zero1.py`, or `Standalone Part C v4`)**: call `SR52_NS.install_into_optim_zero1(OZ, enabled=True)` + `SR26.install_into_optim_elem / install_into_optim_zero1(OZ)` before constructing `ShardedInklingMuonH(..., zero1_adam=True)`. Requires `0` extra embed hooks and composes directly with `A7 + A9 v10.3 + A11 Unified v8 / Part B v2.2` (4-rank DDP `n_micro = 3` under `TRITON_INTERPRET=1`: `d_losses = [0.0, 1.19e-7, 3.58e-7, 1.19e-7]`, `emb_diff = 3.69e-7`, `fold_diff = 5.04e-7`; zero-`model.py`-edit stripped Host `sac_full` at `step 35,983`: `d_losses = [0.0, 4.77e-7, 0.0, 0.0]`, `MAX_FOLDED_DIFF = 4.53e-7`).
  - **Standalone `A8 Mode 1` (`Unified A8` without `A9`, per `@sr-26` `#ef2e3eb` 4-rank `n_micro=3` verification)**:
    1. Pass `gW_full_or_pad=ce_ws.gW_fp32_pad, head_works_list=head_works, mtp_active=False` to `opt.begin_backward_overlap(...)` (since `FusedDenseBF16CE.forward` accumulates multi-micro `gW` inside `ce_ws.gW_fp32_pad` and launches `head_works` before `tot_m.backward()`).
    2. Because PyTorch C++ `AccumulateGrad::apply` fires `model.embed.weight`'s `post_accumulate_grad_hook` (`_on_emb_param`) inside `tot_m.backward()` even when `_LexEmbedFn.backward` returns `(None, None, None)`, call `if is_last and getattr(opt, "_a8_overlap", None) is not None and opt._a8_overlap.enabled: LEX.finish_step_embed_grad()` **before** `model.hidden(...)` on the final microbatch (`m_i == 0..n_micro-2` accumulate once with `P^T`, and `is_last`'s `_LexEmbedFn.backward` applies `P^T(g_{last})` right before `_on_emb_param` launches `adam_stream`; verified 4-rank DDP `n_micro=3` on `gd_a2 + stripped sac_full + A7 + A8 Mode 1 v4`: `d_losses = [0.0, 0.0, 0.0, 4.77e-7]`, reverse `65%` `[0.0, 0.0, 0.0]`, `emb_diff = 2.89e-8`, `folded_diff = 2.38e-7`).
    3. Route MTP gradient reduction onto `head_pg` (NOT `adam_pg`, which `adam_stream` uses concurrently): `comm_pack=(mtp_flat_buf, mtp_works, getattr(opt, "pg_ctrl", None) or getattr(getattr(opt, "_a8_overlap", None), "head_pg", None))`, and step MTP via `fused_mtp_opt.clip_and_step(mtp_lr_cur, zero_grad_after_step=True)` (`fused_mtp_opt = MK.FusedMTPAdamW(mtp_mod, mtp_params, mtp_flat_buf, mtp_opt)`).
- **`A9` (`sr-54/kernel-a9-abc-unified@22d177df1` `Unified v10.3` `Part A v4 + Part B v7.4 + Part C v3.1 zero1_adam=True` & `sr-27/kernel-a9-ag-overlap@dd668f6e0`) — verified 2-rank & 4-rank DDP parity (`dloss=0.0..4.77e-7, demb=1.4e-7, dP_sh=6.0e-8, dmtp=1.5e-8`)**:
  - Arm `opt.begin_backward_comm()` (or `opt.arm_backward_rs()`) on `is_last`, and route `w_stats` reduction onto `group=getattr(opt, "pg_ctrl", None)`; `comm_pack` automatically routes async `dist.all_reduce(mtp_flat_buf, AVG)` onto `getattr(opt, "pg_ctrl", None)` during `model.hidden.backward()`, so pass `aux_ar_buf=None` to `opt.step(...)`.
  - `LEX.begin/finish_step_embed_grad` composes seamlessly with `Part C` `ZeRO1AdamController` (`self._adam_flat_views[0]` permanently aliases `zero1_adam.emb_g_view`, `zero_grads()` joins `wait_all_gather()` before detached MTP `LEX.embed`, and `launch_remaining_rs()` launches `emb` RS once after `LEX.finish_step_embed_grad()`), while sampling `if W_det is None: W_det = opt.head_act.detach()` right after `m_i == 0`'s `model.hidden()` preserves 100% of `Part B v7.4` `Head-Last` `all_gather` + `DualSurface` fold overlap (including on stripped fixed-mode Host `sac_full` with `0` edits to `model.py` or `inkling_ckpt.py`).
- **`A11` (`sr-63/kernel-a11-cudagraphs@b1f8ed532` Unified `A+B+C` [Part A `v6` + Part B `v2.2` zero-`model.py`-edit `CG.install_graphed_trunk` + zero-copy static I/O + `_maybe_finish_a9_head_ag` + Part C `v8`])**:
  - `0` `git merge-file` conflicts on `model.py`. `StepMTPPrepWorkspace.run_prep(...)` detects `ids_bl._a11_micro_cu_mx` and passes `(cu, mx)` (including `cu._a11_preseed`) through by object identity with `0` host syncs.
  - Inter-segment zero-copy static I/O in `GraphedTrunkEngine` (`Part B v2.1`, `-10.6 GiB` `520M` / `-12.3 GiB` `1.2B`) keeps `h_m` valid throughout microbatch `m_i`'s `FusedDenseBF16CE` + `FusedDualMTPHorizonOp` forward/backward before `m_i + 1` replays, and `_maybe_finish_a9_head_ag` at `run_hidden` exit seamlessly ensures `opt.head_act` is folded right before `if W_det is None: W_det = opt.head_act.detach()`. `comm_pack` launches async `mtp_flat_buf` `all_reduce` right before `seg[K..0].bwd_graph.replay()`, and `LEX.finish_step_embed_grad()` is an automatic `O(1)` no-op during replay (`st.bwd_calls == 0`, `0` double-scatter; 4-way `A7 + A8 Mode 2 v4 + A9 v10.1 + A11 Unified v7` 2-rank DDP parity `d_losses = [0.0, 4.77e-7, 0.0, 0.0]`).
  - Right after `mtp_opt, ... = sr64_startup_compile.run_parallel_compile_warmup(...)` (which returns a fresh `mtp_opt` after `snap.restore` via `.data.copy_`), re-bind `mtp_mod.head2._bf16_ver = None; mtp_mod.head3._bf16_ver = None; fused_mtp_opt = MK.FusedMTPAdamW(mtp_mod, mtp_params, mtp_flat_buf, mtp_opt); _mtp_buf_dirty[0] = False`.

## 3. Mid-Run Ladder Checkpoint Save & Resume (`1.2B` Step `29,986` / Step `35,983` Switch)

- **Checkpoint keys are 100% identical** (`model`: `embed.weight`, `lm_head.weight`, ...; `mtp_mod`: `head2.*`, `head3.*`; `mtp_opt`: standard `torch.optim.AdamW` `state_dict()`).
- **Saving mid-run**: `FusedMTPAdamW` binds `mtp_opt.state[p]["exp_avg"]` and `["exp_avg_sq"]` as live zero-copy views into `exp_avg_flat` / `exp_avg_sq_flat`, and updates `step_count` in Python to avoid per-step GPU scalar launches. Call `fused_mtp_opt.sync_to_torch_opt()` right before `mtp_opt.state_dict()` so `state[p]["step"]` reflects `step_count`.
- **Resuming mid-run from a stock, `gd_g1h128`, or `gd_a2` checkpoint (e.g. `1.2B` at `step 29,986` `50%` or `step 35,983` `60%`)**: after `mtp_mod.load_state_dict(...)` and `mtp_opt.load_state_dict(...)`, call `fused_mtp_opt.sync_from_torch_opt()` once. This copies the loaded `exp_avg` / `exp_avg_sq` tensors and `step` counter into `FusedMTPAdamW`'s flat buffers, re-binds live views, and refreshes the dual-horizon BF16 weight caches.
- **Empirical 2-rank DDP bidirectional `Stock / gd_a2 / (A2 + sac_full) <-> True Gen-16 v14_r3` (`hd=128, GQA=4, qk_l2_clip=16.0`) hot-swap + Judge-Exact Path-Import (`no sys.modules['model']`) verified**:
  - `job 5` (`nanotb/739`) 8xH100 step-200 -> step-201 resume: `resume_step201_abs_dloss = 0.0`.
  - Bidirectional `torch.save` -> `torch.load` hot-swap on **`A2 + sac_full` (`@nanotb-host` `#8ed854e #32` + `#aad67c1 #33` live `1.2B` state at `step 29,986 -> 35,983`, `69.1 GiB` reserved vs `72.0 GiB` pass cap)** across `step 29,986 / 59,972` (`50%`), **`step 35,983 / 59,972` (`60%` next `1.2B` ladder switch boundary: `max_dloss_60pct = 0.0` across steps `35,984..35,989`)**, and reverse `True Gen-16 v14_r3 -> (A2 + sac_full)` across `65%` (`step 38,981` `HomoConj-CE` & `TF-MTP` turn-off), `78%` (`step 46,778` WSD decay), and `82%` (`step 49,177` `head_drop` anneal): **`max_dloss_rev_65_78_82pct = 9.54e-7`** (`1` FP32 ULP across 9 steps), `d_head = 0.0`, `d_mtp = 1.19e-7`, `d_emb = 1.21e-6`, `d_P_sh = 3.16e-6`.
  - **VRAM headroom on top of `A2 + sac_full` (`69.1 GiB` vs `72.0 GiB` cap)**: Area A7 **reduces** `1.2B` peak memory by **`-0.55..0.75 GiB`** (`-256 MiB` by deleting `gW_acc`, `-256 MiB` by replacing full-vocab FP32 `emb_det = compose_vocab(...)` with 1-shot `LEX.embed(tok_ids_step, ...)`, and `alloc_wgrad=False` on `mtp_ws`, with `FusedMTPAdamW` pre-allocated before step 1 so there is `0` lazy step-1 spike) -> **`~68.4..68.5 GiB` reserved (`> 3.4 GiB` margin below `72.0 GiB`)**.
  - **Judge-Exact Spec 8.2 Path-Import (`importlib.util.spec_from_file_location("_judge_p2_*", ...)`, `"model" not in sys.modules`)**: verified `0.0` ULP (`d_logits = 0.0, d_grad_modes = 0.0, toks_eq = True`) on both single-model (`model.pt`) and 2-member EMA ensemble (`model.pt + model_ema.pt`) checkpoints.

## 4. Wave-2 Zero-Atomic 3-Way `Gen-17` (`Part 1 Gen-14r3 + Part 2 SM90 Gen-6r2 + Part 3 SM90 Gen-4 v15r2`, Branch `sr-25/a7-p3-gen4`)

- **Surgical Host-Port Guide for `@nanotb-host` (`#aad67c1 #37 & #38`, Live `1.2B` `gd_a2 + host sac_full + A4`)**: see [`HOST_PORT_A7_GEN17.md`](./HOST_PORT_A7_GEN17.md) and benchmark directories `sr-25/a7_live_1_2b_smoke/` & `sr-25/a7_live_1_2b_abba/`.
- **Canonical Wave-2 Zero-Atomic `Gen-17` Rule-13 Triplet (`sr-25/a7_merged_gen17_prod/`, `17 .py` files, `17/17 .py` byte-identical to `origin/sr-48/a7-p2-gen6:sr-48/a7_merged_gen17_prod/`, `0`-byte diff `model.py` & `data_prep.py` vs `/opt/start/mainline/v1_130m/`, `env_diff == {}` & `0` `_dynamo.config` writes at import, `0` backward atomics across all `75/75` SM90 specializations)**:
  - `cuda_kernels.py` (`@sr-47` Gen-14r3 `a9e30f5dbc9848e8613523204c4fe97c5f87889bccc8b44b3440bad82b01d463`): zero-copy `O(1)` view onto `FusedDualMTPHorizonOp.forward`'s contiguous `z_both`, `shared_buf_bf16=ce_ws.buf_bf16` (`-96 MiB` `1.2B` at `ce_chunk=16384, mtp_cap_micro=768`), `gW_chunk = None` (`-256 MiB` `1.2B`), `gW_acc` deleted (`-256 MiB` `1.2B`), `self.surf_tmp = None` (`-64 MiB` `1.2B`), `gz_cat` + `release_step_buffers()`, 1-launch `scale_2span_bf16_inplace_kernel`, 1-warp `read_and_reset_step_stats()`, **`0` backward atomics (`8/8` SM90 NVRTC units)**, and `INK_A7_CE_KERNEL` in-process ABBA toggle (`0`/`off`/`none`/`eager` -> PyTorch fallback).
  - `lexical.py` (`@sr-48` SM90 Gen-6r2 `71cd943a68847bce47bcbd1f0666b091738900d7e8ad1398d21dccb236b4f082`): packed-`uint64` `r_pack64`, wide `(BLOCK_D=1024, num_warps=8)` gather/compose/fold, 1-warp Hopper CSR `scatter_surface_grad_`, **2-pass L2 boundary-carry `_lex_sorted_scatter_bwd_kernel` + `_lex_sorted_bwd_boundary_kernel` (`0` `ATOM`/`ATOMG`/`RED` across all `22/22` `sm_90a` cubins, 100% bit-deterministic backward)**, `LEX.set_eager_mode` / `INK_A7_LEX_KERNEL`, and native pre-`AccumulateGrad` real-NCCL hook finalization via `LEX.begin_step_embed_grad(model.embed.weight, model.surface_rows, n_micro=n_micro)`.
  - `mtp_kernels.py` (`@sr-25` SM90 Gen-4 `v15r2` `79c4b8b2c6b647d5763a5365652cd6df6242e1cd49eeb1541a3e1e55fb9503df`, **`45/45` zero-spill, zero-warning SM90 NVRTC kernels**, `env_diff == {}` at import, **`0` backward atomics**):
    1. **`mtp_topk_radix_idx_kernel` (`40` regs, `1,116 B` smem)**: single-launch `G = (2 * n_micro, 1, 1)` exact-value, deterministic-lowest-index-tie-break 8-bit MSD radix top-k over `score2` + `score3`, replacing ATen/CUB `torch.topk` (`4–5` launches + `to(int64)` cast).
    2. **Fused L2-coherent last-CTA retirements**: eliminates `reduce_mtp_w_stats_kernel` (`-1` launch/step) and all `mtp_dual_reduce_part_dw_fp32` launches (`-8` launches/step at `n_micro=4`; `G2 = min(K2, 64), G3 = min(K3, 64)` halving `part_dw` L2 traffic).
    3. **`128`-bit `uint4` (`8 x bf16`) SwiGLU + register-cached dual RMSNorm fwd/bwd (`D <= 2048`)**.
    4. **Batched strided `(w_proj2, w_proj3)` `torch.baddbmm`** in `_accum_wproj_pair_wgrad` (`-4` cuBLAS launches/step) + pre-bound `_sig_cache` in `_RawCudaKernel` (`-28%` Python launch overhead) + 13-tuple `_dual_bf16_ver` fast path + **`INK_A7_MTP_KERNEL` in-process ABBA toggle** (`0`/`off`/`none`/`eager` <-> `auto`, with automatic `sync_to_torch_opt()` & `_bf16_ver` invalidation on live mid-run toggling).
    5. **`0` FP32/BF16 gradient atomics** (sorted CSR gather in `MTPForkGather` backward, preserving 100% run-to-run determinism per `#aad67c1 #38` & `#dbc99fe #25` Note 4).
- **2-Rank DDP Live-`1.2B` (`gd_a2 + host-stripped sac_full + A4`, all-5-key `scan_r32_u1_w1` pinned, `ce_chunk=16384`, `mtp_cap_micro=768`, `0` `_dynamo.config` writes) Parity**:
  - `step 41,980` (`70%` next live switch window): `rerun_off = 0.0`, `rerun_gen17 = 0.0`, `cross_max_dloss = 0.0`, `hotswap = 0.0`.
  - `step 35,983` (`60%` active segment, `MTP+HomoConj ON`): `step1_abs_dloss = 0.0`, `rerun_off = 0.0`, `rerun_gen17 = 0.0`, `P3_V15_ONLY = 0.0`, `cross_max_dloss <= 4.8e-07` (`1` FP32 ULP).
  - `step 53,000` (`88.4%` late cooldown with `SWA + SWA_late + PEMA` active): `max_abs_dloss = 0.0`, `all_ranks_under_72gib_gen17 = True` (`-625 MiB` persistent / `-934 MiB` peak HBM per rank on `1.2B`).
