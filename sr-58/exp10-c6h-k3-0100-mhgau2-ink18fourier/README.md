# sr-58/exp10-c6h-k3-0100-mhgau2-ink18fourier

Group C (Scale & Merge) `[C][6h]` Pure-Static Cross-Family `K=3` Flagship targeting **`<= 0.1000` Dev AgenticBPB** while remaining **100% Inkling-Only Mandate Compliant** (`2026-12-03 02:45 UTC`).

## Architecture & Training Stack (`--member_mode cross_k3_inkling`)

Built directly on `#1` all-time **`nanotb/395`** (`sr-66/exp08@dfc37d6d`, `0.1025735` in `20,947.5 s`) so Members 0 & 1 retain bit-exact zero-regression performance while replacing the redundant 3rd MHGAU (`Agile-16L`) with our verified `exp09 v2` **Unlooped `18L x 1024D` All-18L Orthonormal DCT-II Split-Band FA3 `Inkling 2 Mini`**:

- **Member 0 (`36%` wall, `Deep-24L/2560 MHGAU`)**: Bit-exact `nanotb/395` Gen-10 Hopper SM90 Hybrid Copy-GAU + SwiGLU with `IsoHomoCopyTikTok` + `SysMacro` + `DualSurface` + `RowEq-AdamH` + `CtxHomoConj` + `TF-MTP-{2,3}` + `OpenHandsBashNorm ExtraDocStreamBuffer` + `PEMA(0.77)` + `Sphere-SWA(0.84)`.
- **Member 1 (`32%` wall, `Wide-16L/4096 MHGAU`)**: Bit-exact `nanotb/395` Wide-16L MHGAU with orthogonal depth/width ratio, distinct window schedule (`2048,4096,8192,-1`), and partitioned `extra/` subsets.
- **Member 2 (`32%` wall, `Inkling 2 Mini 18L x 1024D`, `310.79M` total / `243.69M` non-embed)**:
  - **All-18L Orthonormal DCT-II Split-Band FA3** (`near=64`, `freqs=32`, `full=[3,9,15]`, `sliding W=1024` on remaining 15 layers) + **Full-Attn XSA** (`[3,9,15]`)
  - **Fused SM90 Triton Canon-D + Softcap-SwiGLU** (`mlp_down_radius_scale=1/sqrt(6)`) + **Zero-Copy `squeeze(0)` Block AttnRes** (`blk_sz=3`) + **BoundaryLexMixV** (`[3,6,9,12,15,17]`) + **SMEAR** + **SublayerScale(`2.0, 0.5`)**
  - **Full GAU Training Tricks Ported onto 1-Pass Inkling**: shared `IsoHomoCopyTikTok` + `SysMacro` + `OpenHandsBashNorm ExtraDocStreamBuffer`, `DualSurface` (`LEX.embed` / `LEX.compose_vocab` / `LEX.scatter_surface_grad_` / bit-exact `fold_surface_weights_` before save), Asymmetric `[0, 23]` Logit Softcap + `z_loss=2e-4`, `CtxHomoConj`, `ShardedInklingMuonH` (`PolarExpress-NorMuonH` + ZeRO-1 `lm_head` `RowEq-AdamH` + Zero-Copy Flat Adam + `horizon_b2` + `cooldown_b2=0.992`/`cooldown_muon_b2=0.985` + `emb_wd=0.02`), Fixed Linear Clock-WSD (`stable_end=0.78`), and post-extra OOS `PEMA(0.77)` + `Sphere-SWA(0.84)` selection.
- **Ensemble Calibration (`K=3`, Hybrid Linear/PoE `beta_geo`)**: 50/50 OOS-gated simplex (`w_grid` widened to `10..60%`) + per-member temperatures + Hybrid Linear/PoE (`beta_geo`).

## Failure-Mode Hardening (`RECENT_FAILURES.md` Causes N1–N6)

- **N1**: Member 2 HBM preflight probe exercised on CPU (`NANOTB_TEST_PROBE=1`) and CUDA (`>66 GiB -> split`, `<=66 GiB -> none`), exact 8-tuple `StageLoader` unpacking, zero `clock.remaining()`, never swallows exceptions.
- **N2**: `inkling_split_band_attn.py` computes `(BM_b, BN_b)` unconditionally; `inkling_v2.py:inkling_attn_ref` hard-asserts `not q.is_cuda`.
- **N3**: Resolves `<data>/train` vs `<data>` uniformly across `train.py` and `inkling_trainer.py`.
- **N4**: Forces `=` (not `setdefault`) per-rank `/tmp/nanotb_jit_<uid>_<pid>_r<rank>` for `TMPDIR`/`TEMP`/`TMP`/`tempfile.tempdir`/`TRITON_CACHE_DIR`/`TORCHINDUCTOR_CACHE_DIR`/`TORCH_EXTENSIONS_DIR` before `import tempfile, torch`.
- **N5**: `budget.json: {"seconds": 21600, "test_time_adaptation": false}`, `target_train_wall=20850.0`, `/shared/long_run/sr-58` active.
- **N6**: Prepends `_MODEL_DIR` to `sys.path` in `model.py` (fixed missing `sys.path` insert from base!), zero `sys.modules[__name__]`, verified via `python3 -I` `importlib.util.spec_from_file_location`.

## Verification Summary

- `py_compile` on all 27 `.py` files: **PASS**
- Banned / `/data/dev` / `sys.modules[__name__]` / `clock.remaining` audit: **0 hits (PASS)**
- Production `Inkling2Mini-18L-Fourier` layout & params: **`310.79M` total / `243.69M` non-embed**, `full=[3,9,15]`, `blex=[3,6,9,12,15,17]` (**bit-exact match to `exp09 v2`**)
- 2-Rank Gloo DDP E2E Smoke Test #1 (`--max_steps 9`, `NANOTB_TEST_PROBE=1`): **PASS** (all 3 members + probe + `PEMA`/`SWA` + `dist.destroy_process_group()`)
- 2-Rank Gloo DDP E2E Smoke Test #2 (`--max_steps 0 --target_train_wall 36`, `NANOTB_TEST_PROBE=1`): **PASS** (`wall=31.8s` vs `36.0s` target)
- Isolated `python3 -I` `spec_from_file_location` `model.load(out, "cpu")`: **PASS** (`['_M', '_M', '_InklingM']`, roundtrip/offsets exact, `ens_causal=0.00e+00`, `ink_causal=0.00e+00`, `hyb_poe_causal=0.00e+00`, `b2_diff=3.58e-06`, `K=3` OOS calibration accepted `[0.3, 0.6, 0.1]`, `eval_inkling_tool_args_bpb` PASS)
- Tarball `/workspace/exp10_6h_k3_0100.tar.gz`: **`202,375 B`**, `sha256=74d1bf1574960202109d620a62ac67248e9164047d200b20c0506b75c50f8f1a`, `nanotb.judge.check_submission == None`
