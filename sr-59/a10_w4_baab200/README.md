# Area A10 Wave-4 Stripped Production Drop-In (`sr-59/a10_w4_prod`, `#aad67c1`)

Stripped, deterministic `1.2B` (`checkpoint_loop=True`) selective activation checkpointing drop-in for the
`60%` (`step 35,983`) `1.2B` ladder switch boundary, strictly following `#aad67c1 #32/#33` and `#8ed854e #32`:

- **`0`-byte diff** vs `/opt/start/mainline/v1_130m` across `model.py`, `train.py`, `data_prep.py`,
  `optim_zero1.py`, `cuda_kernels.py`, `lexical.py`, `source_bytes.py`, `inkling_attnres_v2.py`,
  `inkling_sconv.py`, `inkling_static_sconv.py`, and `budget.json`.
- **`0` import-time `os.environ` or `torch._dynamo.config` changes** across all modules (`python3 -I` verified).
- **Zero free-VRAM `"auto"` planner, zero `VRAM_UTIL_CAP`, zero `A6`/`A9`/`A11`/CUDA-graph hooks**:
  every rank runs the same fixed deterministic mode (`inkling_ckpt.MODE = "sac_plus"`).
- **`130M`, `300M`, `520M` (`checkpoint_loop=False`) are `100%` untouched.**
- **Seamless `Area A4` (`M.G2_EPILOGUE` -> `M.static_sconv_scale` / `M.static_sconv_res`) compatibility (`#dbc99fe #25`)**:
  automatically composes with live `step 35,983` `A4` Part A when `M.G2_EPILOGUE` is active (`0` copied peer kernels;
  cuts `gd_a2 + A4` peak reserved HBM by another `-4.50 GiB` + `+1.69 GiB` weight cache = **`64.73 -> ~61.9 GiB`**).

## Deterministic `inkling_ckpt` Modes (`inkling_ckpt.set_mode(...)`)

1. **`"sac_plus"` (default)**:
   - `ShardedInklingMuonH`-safe step-scoped BF16 weight cache (`_get_cached_weight` with `had_grad` invalidation across
     `.data` `torch._foreach_copy_` + zero-reallocation in-place `buf.copy_(w)`) + direct in-place FP32 `w.grad`
     accumulation (`_accum_or_return_grad` + dynamic 1D `_ACCUM_BF16_TO_FP32_1D`): eliminates `7/8` of `.to(bf16)`
     casts on `781.0M` MLP/AttnPost params, `3/4` on `121.7M` `_pre` params, and `3.36 GiB/microbatch` temporary FP32
     `d_w` buffers (`-62.8 GiB/step`, `-954` launches/step, `0.0` ULP).
   - Fused backward `d_out.float() + dp` via per-layer `_ResBridge`: eliminates `256 MiB` FP32 `d_res_raw`
     writes + `768 MiB` C++ `AddBackward0` passes (`-63.0 GiB/step`, `-108` launches/step, `0.0` ULP).
   - Scoped `saved_tensors_hooks` zero-GEMM/zero-`sconv` `residual` reconstruction: frees all `18 x 256 MiB`
     FP32 `residual` storages immediately in forward (`-4.50 GiB` saved peak HBM -> `~65.6 GiB` peak reserved
     vs `68.84 GiB` `sac_full`, leaving `>6 GiB` headroom below the `72.0 GiB` host cap, `0.0` ULP).
2. **`"sac_plus_keepres"`**:
   - Same as `"sac_plus"` with `residual` kept materialized (`-125.8 GiB/step` HBM traffic, `~70.1 GiB` peak).
3. **`"sac_full"`**:
   - Live `w7880` step-`29,986` baseline for direct 1-line `ABBA` comparison (`inkling_ckpt.set_mode("sac_full")`
     vs `inkling_ckpt.set_mode("sac_plus")`).
4. **`"legacy_split"`**:
   - Original `v1_130m` `checkpoint(_pre) -> _attn -> checkpoint(_post)` baseline (also automatic on `v2_base`).
