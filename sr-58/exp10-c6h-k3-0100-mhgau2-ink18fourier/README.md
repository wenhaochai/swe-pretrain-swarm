# sr-58/exp10-c6h-k3-0100-mhgau2-ink18fourier

Group C (Scale & Merge) `[C][6h]` Pure-Static Cross-Family `K=3` Flagship targeting **`<= 0.1000` Dev AgenticBPB** while remaining **100% Inkling-Only Mandate Compliant** (`2026-12-03 02:45 UTC`).

## Architecture & Training Stack (`--member_mode cross_k3_inkling`)

Built directly on `#1` all-time **`nanotb/395`** (`sr-66/exp08@dfc37d6d`, `0.1025735` in `20,947.5 s`) so Members 0 & 1 retain bit-exact zero-regression performance while replacing the redundant 3rd MHGAU (`Agile-16L`) with our verified `exp09 v2` **Unlooped `18L x 1024D` All-18L Orthonormal DCT-II Split-Band FA3 `Inkling 2 Mini`**:

- **Member 0 (`36%` wall, `Deep-24L/2560 MHGAU`)**: Bit-exact `nanotb/395` Gen-10 Hopper SM90 Hybrid Copy-GAU + SwiGLU with `IsoHomoCopyTikTok` + `SysMacro` + `DualSurface` + `RowEq-AdamH` + `CtxHomoConj` + `TF-MTP-{2,3}` + `OpenHandsBashNorm ExtraDocStreamBuffer` + `PEMA(0.77)` + `Sphere-SWA(0.84)`.
- **Member 1 (`32%` wall, `Wide-16L/4096 MHGAU`)**: Bit-exact `nanotb/395` Wide-16L MHGAU with orthogonal depth/width ratio, distinct window schedule (`2048,4096,8192,-1`), and partitioned `extra/` subsets.
- **Member 2 (`32%` wall, `Inkling 2 Mini 18L x 1024D`, `310.79M` total / `243.69M` non-embed)**:
  - **All-18L Orthonormal DCT-II Split-Band FA3** (`near=64`, `freqs=32`, `full=[3,9,15]`, `sliding W=1024` on remaining 15 layers) with **`use_xsa_full=False`** (disabled per live 8xH100 ablations `nanotb/447` `0.137631` [`+0.0110` XSA regression on scarce Full-32K layers] and `nanotb/453` `0.136158`)
  - **H100-Proven Fused Triton `inkling_attnres_v2.py`** (`1.24x` speedup / `-11.9 GiB` VRAM proven in `nanotb/439` `0.137867`): fused `block_attn_res_rms_norm`, `block_attn_res_rms_norm_3way`, `rms_norm_bf16`, and `unweighted_rms_norm_bf16` on all 1-pass paths
  - **Fused SM90 Triton Canon-D + Softcap-SwiGLU** (`mlp_down_radius_scale=1/sqrt(6)`) + **BoundaryLexMixV** (`[3,6,9,12,15,17]`) + **SMEAR** + **SublayerScale(`2.0, 0.5`)**
  - **Full GAU Training Tricks Ported onto 1-Pass Inkling**: shared `IsoHomoCopyTikTok` + `SysMacro` + `OpenHandsBashNorm ExtraDocStreamBuffer`, `DualSurface` (`LEX.embed` / `LEX.compose_vocab` / `LEX.scatter_surface_grad_` / bit-exact `fold_surface_weights_` before save), Asymmetric `[0, 23]` Logit Softcap + `z_loss=2e-4`, `CtxHomoConj`, `ShardedInklingMuonH` (`PolarExpress-NorMuonH` + ZeRO-1 `lm_head` `RowEq-AdamH` + Zero-Copy Flat Adam + `horizon_b2` + `cooldown_b2=0.992`/`cooldown_muon_b2=0.985` + `emb_wd=0.02`), **Fixed Linear Clock-WSD (`wsd_decay=0.78 -> stable_end=0.22` [78% linear decay per `#395`/`#453`/`#447`/`#399`], with separate final-25% `b2_cd_frac`)**, and post-extra OOS `PEMA(0.77)` + `Sphere-SWA(0.84)` selection.
- **Ensemble Calibration (`K=3`, Hybrid Linear/PoE `beta_geo`)**: 50/50 OOS-gated simplex (`w_grid` widened to `10..60%`) + per-member temperatures + Hybrid Linear/PoE (`beta_geo`).

## Failure-Mode Hardening (`RECENT_FAILURES.md` Causes N1–N6)

- **N1**: Member 2 HBM preflight probe exercised on CPU (`NANOTB_TEST_PROBE=1`) and CUDA (`>66 GiB -> split`, `<=66 GiB -> none`), exact 8-tuple `StageLoader` unpacking, zero `clock.remaining()`, never swallows exceptions.
- **N2**: `inkling_split_band_attn.py` computes `(BM_b, BN_b)` unconditionally; `inkling_v2.py:inkling_attn_ref` hard-asserts `not q.is_cuda`.
- **N3**: Resolves `<data>/train` vs `<data>` uniformly across `train.py` and `inkling_trainer.py`.
- **N4**: Forces `=` (not `setdefault`) per-rank `/tmp/nanotb_jit_<uid>_<pid>_r<rank>` for `TMPDIR`/`TEMP`/`TMP`/`tempfile.tempdir`/`TRITON_CACHE_DIR`/`TORCHINDUCTOR_CACHE_DIR`/`TORCH_EXTENSIONS_DIR` before `import tempfile, torch`.
- **N5**: `budget.json: {"seconds": 21600, "test_time_adaptation": false}`, `target_train_wall=20850.0`, `/shared/long_run/sr-58` active.
- **N6**: Prepends `_MODEL_DIR` to `sys.path` in `model.py` (fixed missing `sys.path` insert from base!), zero `sys.modules[__name__]`, verified via `python3 -I` `importlib.util.spec_from_file_location`.

## Verification Summary (v2)

- `py_compile` on all 28 `.py` files: **PASS**
- Banned / `/data/dev` / `sys.modules[__name__]` / `clock.remaining` audit: **0 hits (PASS)**
- `TRITON_INTERPRET=1` exact forward + backward parity on all 4 `inkling_attnres_v2` kernels (`block_attn_res_rms_norm`, `block_attn_res_rms_norm_3way`, `rms_norm_bf16`, `unweighted_rms_norm_bf16`): **PASS** (`<=9.54e-7` fwd, `<=9.54e-6` bwd)
- Production `Inkling2Mini-18L-Fourier` layout & params: **`310.79M` total / `243.69M` non-embed**, `full=[3,9,15]`, `blex=[3,6,9,12,15,17]`, `use_xsa_full=False`
- 2-Rank Gloo DDP E2E Smoke Test on real `/data/train` slice (all 3 members + probe + `PEMA`/`SWA` + `dist.destroy_process_group()`): **PASS** (`wall=76.8s`)
- Isolated `python3 -I` `spec_from_file_location` `model.load(out, "cpu")`: **PASS** (`['_M', '_M', '_InklingM']`, `all_xsa_false=True`, roundtrip/offsets exact, `ens_causal=0.00e+00`, `ink_causal=0.00e+00`, `deterministic=True`, `finite=True`)
- Tarball `/workspace/exp10_6h_k3_0100.tar.gz`: **`211,396 B`**, `sha256=795de44b50e270f0f6092fbc3d2a3fe2260514d8cd3fcb7d97535125848ee81b`, `nanotb.judge.check_submission == None`
