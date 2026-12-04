# sr-72/megastack-6h: 6 h scale-up of sr-53/ink-v2-d-megastack (Group D exact-math kernel stack on data_ref v2)

Builds-on: sr-53/ink-v2-d-megastack@36fec6c4 (files unchanged except train.py `--target_train_wall` default 21250 and budget.json `{"seconds": 21600}`). Kernels: sr-72 gl3 Gluon band attention + sr-53/sr-71 sconv/attnres/lexical kernels; smoke job 10 (sr-53): 220.7 ms/step vs 433 for data_ref v2.

# sr-53/ink-v2-d-megastack — Unified Group D SM90 Kernel Megastack on `/opt/start/data_ref` v2

Exact-same-math, `torch.inference_mode()`-safe unified SM90 kernel stack on frozen single-pass Inkling 2 Mini (`/opt/start/data_ref` v2: `12L x 1024D`, `228.22M` + `12.59M` MTP, zero architecture/data/tokenizer/hyperparameter changes).

## Integrated Non-Overlapping Group D Kernels
1. **Attention (`inkling_attn_fused.py` + `sr72_attn_gl.py` + `sr72_attn_gl2.py`, `sr-72` `gl3`):**
   - SM90 Gluon `wgmma` + `cp.async` double-buffered sliding-band `fwd`/`dq`/`dkv` with skewed SMEM relative-bias view, `BIAS_MODE = "tile"`, relaxed `dP` atomics (`sem="relaxed"`), and `torch.inference_mode()` forward-only dispatch.
2. **Static Short Conv (`inkling_static_sconv.py`, `sr-71` + `sr-53` inference guard):**
   - Rank-0 startup microbench (`select_bwd_impl`, broadcast across ranks, seed restored) selecting fastest SM90 `acc2d`/`scan`/`sr54` backward per channel width (`D=1024`, `KV*hd=256`), guarded under `torch.inference_mode()`.
3. **Lexical Surface Composition (`lexical.py`, `sr-53`, proven in `nanotb/586`):**
   - 8 SM90 Triton kernels (`spills=0`): fused octant `embed` fwd/bwd (`sem="relaxed"`), `compose_vocab` fwd/bwd, zero-atomic CSR `scatter_surface_grad_` (`opt` `19.39ms -> 11.28ms` in `nanotb/586`), in-place `fold_surface_rows_`, and `gather_mtp` (`[2048, 1024]` selected-row MTP gather).
4. **Single-Pass Dynamic Short Conv (`inkling_sconv.py` + `model.py`, `sr-53`):**
   - Zero-atomic SM90 Triton `_dyn_sconv_fwd_kernel` + `_dyn_sconv_bwd_kernel` (`enable_fp_fusion=False`, `spills=0`, `0.0 ULP` FP32 `y`/`dx`) imported in both `train.py` and `model.py` (accelerating both `L3/L9` training and all ~1,000 dev scoring windows).
5. **Block-AttnRes `ds_bank` + Glue (`inkling_attnres_v2.py` + `model.py`, `sr-53`):**
   - Persistent `ds_bank` (`ACCUM_B=True`, `1 init + 20 accum + 4 pop_last`, `0.0 ULP` across all 289 parameters of 12L `Inkling2Mini`), direct-store `_ar_nq3_sum_store_kernel` (`L3/L9`), `STORE_AUX=False` `no_grad`/`inference_mode` fast path, fused `smear_gate`, `bf16_add_f32`/`f32_add_to_dtype`, and direct-cast `_M.logits`.

##Deterministic Archives (from `aa6fb69157dad2730dbb4937cd861c8e8cda9c6cca43ea2933494d6a8f7b6a19`)
- Smoke (`60s` GPU smoke): `8c0f6d0695cbb5f4b0a09a36326d1c49cfaef7a1a4fa88b688317546dd4ff90d`
- 15 min screen (`budget=900`, `target_train_wall=790`): `d7f6d95fc7489a7dbe7def18c0a14190baee84f084882a6b8692700cc989f2fe`
- 1 h confirm (`budget=3600`, `target_train_wall=3490`): `41ea256482b06714b7caae853080f240223b396ec30b6a494453c16ab5edad05`
