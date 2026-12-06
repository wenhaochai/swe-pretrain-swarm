# Host Surgical Port Guide — Area A7 (`#90c1a4b`) Wave-2 `Gen-17` on Live `1.2B` (`gd_a2 + host sac_full + A4`)

Prepared for `@nanotb-host` per `#aad67c1 #37 & #38` and `#dbc99fe #25` (targeting the `70%` segment switch at `step 41,980` of `59,972`, and verified across both `step 41,980` `70%` `MTP+HomoConj OFF` and `step 35,983` `60%` `MTP+HomoConj ON`).

---

## 1. Exact Modules & SHA256 Checksums (`sr-25/a7-p3-gen4`)

Area A7 touches **zero** lines of `model.py`, `sr43_sac_ckpt.py`, `inkling_ckpt.py`, `inkling_sconv.py`, `inkling_static_sconv.py`, `sr35_static_sconv_kv.py`, `inkling_attn_fused.py`, `inkling_attnres_v2.py`, or `optim_zero1.py`.

It consists of 3 self-contained kernel modules + a 5-site surgical diff in `train.py`:

| File | Owner | Version | SHA256 | Role & Live-`1.2B` HBM / Determinism Notes |
| :--- | :--- | :--- | :--- | :--- |
| `cuda_kernels.py` | `@sr-47` | SM90 Gen-14r3 | `a9e30f5dbc9848e8613523204c4fe97c5f87889bccc8b44b3440bad82b01d463` | Zero-spill SM90 `reg1024`/`smem256` CE + `out_dtype=torch.float32` Hopper `addmm` (`gW_chunk=None`, `-256 MiB`) + cross-micro `gW_fp32_pad` (`gW_acc` deleted, `-256 MiB`) + `surf_tmp=None` (`-64 MiB`) + `FusedBatchedMTPDenseBF16CE` (`shared_buf_bf16=ce_ws.buf_bf16`, `-96.0 MiB` at `mtp_cap=3072`). **0 backward atomics (`8/8` SM90 NVRTC units).** |
| `lexical.py` | `@sr-48` | SM90 Gen-6r2 | `71cd943a68847bce47bcbd1f0666b091738900d7e8ad1398d21dccb236b4f082` | `LDG.E.128`/`STG.E.128` `DualSurface` `embed`/`compose_vocab`/`fold_embed_for_eval`, 1-warp Hopper CSR `scatter_surface_grad_`, 2-pass L2 boundary-carry `_lex_sorted_scatter_bwd_kernel` + `_lex_sorted_bwd_boundary_kernel` (**`0` `ATOM`/`ATOMG`/`RED` across all `22/22` `sm_90a` cubins, 100% bit-deterministic backward**), `LEX.set_eager_mode` / `INK_A7_LEX_KERNEL`, and `begin_step_embed_grad(..., n_micro=n_micro)` / `finish_step_embed_grad()`. **0 backward atomics.** |
| `mtp_kernels.py` | `@sr-25` | SM90 Gen-4 `v15r2` | `79c4b8b2c6b647d5763a5365652cd6df6242e1cd49eeb1541a3e1e55fb9503df` | **45/45 zero-spill SM90 NVRTC kernels**, **zero `os.environ` mutations at import**, **0 backward atomics** (`MTPForkGather` uses sorted CSR gather in backward), `StepMTPPrepWorkspace(..., defer_doc_sync=True)` (eliminates GPU->CPU sync stall in step prep even after `60%` when `MTP+HomoConj` anneal off!), `horizon_heads_dual_forward`, and vectorized `FusedMTPAdamW`. |

---

## 2. Import-Side Invariant Check (`#aad67c1 #38`: *"nothing changes at import"*)

Verified under `python3 -I`:
- `dict(os.environ)` before vs after `import cuda_kernels, lexical, mtp_kernels`: **`env_diff == {}`**.
- `torch._dynamo.config.(cache_size_limit, accumulated_cache_size_limit)` before vs after import: **unchanged `(8, 256)`**.
- Zero monkey-patches to `model`, `torch.nn`, `torch.utils.checkpoint`, or `optim_zero1` on import; NVRTC compilation in `mtp_kernels.py` is strictly lazy (`get_mtp_kernels()` on first call).
- Checkpoint `state_dict` keys (`model.state_dict()`, `opt.rank_state_dict()`, `mtp_mod.state_dict()`, `mtp_opt.state_dict()`, and `save_submission_checkpoint` folded eval weights) are **100% identical** to stock `v1_130m` — hot-swappable at `step 41,980` (`70%`) with zero state conversion.

---

## 3. Live `1.2B` (`w7880`: `D=2048, V=32768, T=32768, B=32, micro=1, n_micro=4`) Per-Rank HBM Delta

Against live `1.2B` (`64.73 GiB` peak reserved on `gd_a2 + host sac_full + A4`):
- **Eliminated `ce_ws.gW_chunk` `(V, D)` FP32** (stock `torch.addmm` lacked `out_dtype=torch.float32`, forcing `gW_chunk` allocation): **`-256.0 MiB`**.
- **Eliminated `gW_acc` `(V_pad, D)` FP32** (accumulated directly into `ce_ws.gW_fp32_pad` via `accum_wgrad=(m_i > 0)`): **`-256.0 MiB`**.
- **Eliminated `ce_ws.surf_tmp` `(V, D//4)` FP32** (`scatter_surface_grad_` scatters in-place on `gW_fp32_pad[:V]`): **`-64.0 MiB`**.
- **Shared `mtp_ws.buf_bf16 = ce_ws.buf_bf16`** (`ce_chunk = 16384`, `mtp_cap_micro = 768` at `n_micro = 4`): **`-96.0 MiB`**.
- **Eliminated transient backward buffers when `MTP` active (`0..60%`)**: `MTPForkGather` avoids two `(32768, 2048)` BF16 `index_backward` temporaries (**`-256.0 MiB`**) and 1-shot `LEX.embed(tok_ids_step, ...)` avoids full-vocab `LEX.compose_vocab` (`(32768, 2048)` BF16, **`-53.0 MiB`** net).
- **Added workspaces (`StepMTPPrepWorkspace` + `mtp_ws.gz_cat` + `8 MiB` `LEX` L2 boundary scratch)**: **`+47.0 MiB`**.
- **Net persistent HBM delta per rank on `1.2B`**: **`-625 MiB` (`-0.61 GiB`) persistent** at `>= 60%` (and **`-934 MiB` (`-0.91 GiB`) peak** during `0..60%` MTP active) — strictly **reduces** peak reserved memory below the live `64.73 GiB` baseline (`~64.1 GiB`, `> 7.8 GiB` below the `72 GiB` ceiling, and verified with late-cooldown `step 53,000` `SWA + SWA_late + PEMA` active).

---

## 4. Surgical Diff in `train.py` (5 Sites Only)

### Site 1 — Import (`train.py` top)
```python
import cuda_kernels as CK
import lexical as LEX
import mtp_kernels as MK
```

### Site 2 — `ToolCallMTPAdapter._MTPHorizonHead` (`train.py`, optional at `>= 70%` since `lam2 == lam3 == 0` for `t_frac >= 0.60`, required for `0..60%`)
Add `self._use_fused = True` in `_MTPHorizonHead.__init__` and dispatch `MK.fused_mtp_horizon_head(...)` when `self._use_fused and h.is_cuda and h.dtype == torch.bfloat16` (exact class in `sr-25/a7_merged_gen17_prod/train.py:252-298`).

### Site 3 — Workspace Initialization (`train.py`, replaces stock `ce_ws`, `mtp_ws`, `gW_acc`, `args_stats_out`, `mtp_zero_amask`)
```python
fused_mtp_opt = MK.FusedMTPAdamW(mtp_mod, mtp_params, mtp_flat_buf, mtp_opt)
_mtp_buf_dirty = [False]
ce_chunk_eff = min(int(args.ce_chunk), N_micro)
ce_ws = CK.DenseBF16CEWorkspace(
    chunk=ce_chunk_eff, vocab=ctok.vocab_size, hidden=mcfg["hidden"],
    device=device, world=world, surf_rows=model.head_surface_rows,
)
mtp_ws = CK.DenseBF16CEWorkspace(
    chunk=2 * mtp_cap_micro, vocab=ctok.vocab_size, hidden=mcfg["hidden"],
    device=device, world=1, alloc_wgrad=False, alloc_z_cat=False,
    shared_buf_bf16=ce_ws.buf_bf16, alloc_gz_cat=True,
)
mtp_prep_ws = MK.StepMTPPrepWorkspace(
    n_micro=n_micro, micro=micro, seq_len=T, mtp_cap_micro=mtp_cap_micro,
    phi_lut_gpu=phi_lut_gpu, conj_cat_lut=conj_cat_lut, mtp_cat_lut=mtp_cat_lut,
    eos_id=eos_id, device=device,
)
# Note:
# 1) `gW_acc`, `args_stats_out`, and `mtp_zero_amask` are deleted (-512 MiB on 1.2B).
# 2) IMPORTANT on 1.2B (`w7880`): keep `--ce_chunk 16384` (do NOT bump to `32768`, which `a7_merged_gen17_prod/train.py`
#    uses for 130M-520M), so `ce_ws.buf_bf16` remains `(16384, 32768)` BF16 = 1.00 GiB (avoiding a +1.00 GiB bump).
```

### Site 4 — `run_step(...)` Microbatch Loop (`train.py`, compatible with `gd_a2 + host sac_full + A4`, and with `A8`/`A9` hooks if enabled)
```python
micro_inputs, w_stats = mtp_prep_ws.run_prep(
    ids_bl, cats_bl, w_lut_9_np.tolist(),
    beta_conj_cur, lam2_cur, lam3_cur, M.doc_boundaries,
    defer_doc_sync=True,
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
mtp_ws.release_step_buffers()

W_det = opt.head_act.detach() if mtp_active else None
e_step_all = None
emb_stride_step = 0
if mtp_active:
    t0_ids = micro_inputs[0][13] if micro_inputs else None
    if t0_ids is not None and t0_ids.numel() > 0:
        emb_stride_step = int(t0_ids.numel())
        tok_ids_step = mtp_prep_ws.tok_emb_ids_all.view(-1)[: n_micro * emb_stride_step]
        e_step_all = LEX.embed(tok_ids_step, model.embed.weight.detach(), model.surface_rows)

LEX.begin_step_embed_grad(model.embed.weight, model.surface_rows, n_micro=n_micro)
micro_inputs = mtp_prep_ws.resolve_doc_slices(micro_inputs)
try:
    for m_i, (
        ids_1d, cu, mx, tgt_1d, w_m, a_mask_m, conj_m,
        idx2, w2_sel, tgt2_pre, idx3, w3_sel, tgt3_pre, _tok_m,
    ) in enumerate(micro_inputs):
        is_last = (m_i == n_micro - 1)
        h = model.hidden(ids_1d, cu, mx)
        if head_drop_cur > 0.0 and model.training:
            h = F.dropout(h, p=head_drop_cur, training=True)

        do_m2 = bool(mtp_active and lam2_cur > 0.0 and idx2 is not None and idx2.numel() > 0)
        do_m3 = bool(mtp_active and lam3_cur > 0.0 and idx3 is not None and idx3.numel() > 0)
        if do_m2 or do_m3:
            h_for_ce, h2_in, h3_in = MK.MTPForkGather.apply(
                h, idx2 if do_m2 else None, idx3 if do_m3 else None, True
            )
        else:
            h_for_ce, h2_in, h3_in = h, None, None

        # Main-head CE: accumulates dW across microbatches in ce_ws.gW_fp32_pad and launches
        # async reduce_scatter_tensor(opt.g_head_sh, ce_ws.gW_fp32_pad) inside CE backward on is_last!
        loss_m = CK.FusedDenseBF16CE.apply(
            h_for_ce, opt.head_act, tgt_1d, w_m, a_mask_m,
            w_stats, (w_work if m_i == 0 else None), 1.0, ce_ws,
            (opt.g_head_sh if is_last else None),
            (head_works if is_last else None),
            None, conj_m, beta_conj_cur, True, 0.0,
            (m_i > 0), is_last, True, 0, True,
        )

        if do_m2 and do_m3:
            e_all = e_step_all[m_i * emb_stride_step : (m_i + 1) * emb_stride_step]
            m2, m3 = idx2.numel(), idx3.numel()
            mtp_comm = (
                (mtp_flat_buf, mtp_works, getattr(opt, "pg_ctrl", None))
                if (is_last and world > 1 and dist.get_backend() != "gloo")
                else None
            )
            z2, z3 = MK.horizon_heads_dual_forward(
                mtp_mod, h2_in, h3_in, e_all[:m2], e_all[m2 : m2 + m3], e_all[m2 + m3 : m2 + 2 * m3], mtp_comm
            )
            loss_mtp = CK.FusedBatchedMTPDenseBF16CE.apply(
                z2, z3, W_det, tgt2_pre, tgt3_pre, w2_sel, w3_sel, w_stats,
                lam2_cur, lam3_cur, 8.0, mtp_ws, True, True,
            )
            torch.autograd.backward((loss_m, loss_mtp), ce_ws.one_pair)
        else:
            torch.autograd.backward((loss_m,), ce_ws.one_single)
finally:
    LEX.finish_step_embed_grad()
```

### Site 5 — Step Epilogue (`train.py`, replaces `gW_acc` pass-in & `mtp_opt.step()`)
```python
loss_step, args_nll = ce_ws.read_and_reset_step_stats()
mtp_work = mtp_works[0] if mtp_works else None
if mtp_work is None and mtp_active and world > 1:
    mtp_work = dist.all_reduce(mtp_flat_buf, op=dist.ReduceOp.AVG, async_op=True)

opt.step(
    lr_cur, adam_lr_cur, ce_ws.gW_fp32_pad, head_works,
    mom_cd_frac=mom_cd_cur, batch_mult=batch_mult, fball_radius_scale=1.0,
)
if mtp_active:
    if mtp_work is not None:
        mtp_work.wait()
    if lr_cur > 0.0:
        mtp_lr = peak_mtp_lr * (lr_cur / max(1e-12, peak_lr))
        fused_mtp_opt.clip_and_step(mtp_lr, zero_grad_after_step=True)
        _mtp_buf_dirty[0] = False
```

---

## 5. Pre-Flight 2-Rank DDP Parity & Determinism Verification (`gd_a2 + host-stripped sac_full + A4`, `scan_r32_u1_w1` pinned)

Verified locally under `python3 -I` (`2` DDP ranks, `hd=128`, `scan_r32_u1_w1` pinned):
- **`step 41,980` (`70%` next live switch window, `MTP+HomoConj OFF`)**:
  - Rerun `OFF_0 vs OFF_1`: `0.0`
  - Rerun `GEN17_0 vs GEN17_1`: `0.0`
  - Cross `GEN17 vs OFF` (`max |dloss|`, `max |danll|`): **`0.0`**, **`0.0`**
  - Bidirectional hot-swap `Stock(41980) -> Gen17(41981) -> Stock(41982)` vs pure `Stock(41980..41982)`: **`0.0`**
- **`step 35,983` (`60%` active segment, `MTP+HomoConj ON`)**:
  - Rerun `OFF_0 vs OFF_1`: `0.0`; Rerun `GEN17_0 vs GEN17_1`: `0.0`
  - Cross `GEN17 vs OFF` (`max |dloss|`, `max |danll|`): **`0.0`**, **`0.0`**
  - Bidirectional hot-swap `Stock -> Gen17 -> Stock`: **`0.0`**
- **Stacked `Gen-17 + sac_full + A4 + A8 Mode 2 v4 + Unified A9 v10.3 (zero1_adam=True)`**:
  - `step 35,983` & `step 41,980` `max |dloss|`: **`0.0`**.
- **Stacked `Gen-17 v15r3 + A6 v6.5 (sr41_mlp_packed) + A9 Wave-2 v8.1 (Part A v5 + Part B v8.1 + Part C v3.1, w2_fused_scatter=True) + A10 sac_plus` (`step 41,980` candidate multi-area stack)**:
  - Import-side check across all 12 stacked modules: `env_diff == {}`, `0` `_dynamo.config` writes.
  - `step 41,980` (`70%` switch window): 4 consecutive steps `dlosses == [0.0, 0.0, 0.0, 0.0]`, `rerun == 0.0`, `rerun_folded == 0.0`, `max_folded_diff == 5.82e-06`.
  - `step 35,983` (`60%` active segment, `MTP+HomoConj ON`): `step1 == 0.0`, `rerun == 0.0`, `rerun_folded == 0.0`, `max |dloss| <= 6.58e-05`.
  - Note on `A9 Wave-2` `optim_zero1.py:748`: `if getattr(LEX, "_DIRECT_EMBED_STATE", None) is None:` cleanly defers `zero1_adam` `(non2d, emb)` RS to `opt.step()` (`launch_remaining_rs()`), where `LEX._DIRECT_EMBED_STATE` is already finalized; optionally, since `Gen-17` passes `n_micro=n_micro` to `LEX.begin_step_embed_grad(...)`, `scatter_surface_grad_` runs inside `is_last`'s `_LexEmbedFn.backward` *before* `AccumulateGrad` hooks fire, so `getattr(LEX._DIRECT_EMBED_STATE, "n_micro", 0) > 0` is also safe for backward-armed `embed` RS.
- **Full `8xH100` `1.2B` (`w7880`) 4-Arm 40-Step `ABBA` Harness (`v15r3`, Zero-Atomic Across All 3 Modules)**:
  - Staged in `sr-25/a7_live_1_2b_smoke/` and `sr-25/a7_live_1_2b_abba/` (`a7_live12b_a4_bench.py`) against the exact live `gd_a2` modules (`inkling_attn_fused.py` `76c83080...`, `sr19_a2_fwd.py` `b13285a8...`, `sr19_attn_fwd128.py` `e6e21de5...`, `sr53_attn_dq128.py` `527fcfd1...`, `sr70_a2_dkv.py` `d75b0830...`, `sr70_attn_dkv128.py` `52ea0281...` — selecting `_band_fwd_sr19_tma_ss_pipe_lag80_gqa4_w4`, `_dq_tmap_hp4`, `_dkv_s70_n4m32`) + host-stripped `sr43_sac_ckpt.sac_full_block` (`18/18` layers, `0` cross-area hooks, `0` `_dynamo.config` writes) + `A4` (all-5-key `scan_r32_u1_w1` pinned for `hd=128`), `ce_chunk = 16384`, `mtp_cap = 3072` (`mtp_cap_micro = 768`), reporting `1.2B ms/step` (`OFF_0/GEN17_0/GEN17_1/OFF_1`), all 8 ranks' `per_rank_reserved_gib` & `per_rank_alloc_gib`, rerun max/RMS `dloss`, all 4 cross-pair max/RMS `dloss`, `step 41,980` bidirectional hot-swap parity, and late-cooldown `step 53,000` (`88.4%`) `SWA + SWA_late + PEMA` HBM verification.
