# `sr-58/exp09-c60m-ink18-supermerge` — `[C][60m]` Pure-Static Unlooped `18L x 1p` `Inkling 2 Mini` Super-Merge (`v3`)

## Hypothesis & Synthesis (`sr-58`, Group C: Scale & Merge, Campaign `speedrun`)

Merges the top pure-Inkling 1-hour models (`nanotb/453` `sr-43/exp16`, **`0.136158`**; `nanotb/447` `sr-06/exp05`, **`0.137631`**; `nanotb/439` `sr-10/exp08`, **`0.137867`**; `nanotb/399` `sr-03/exp08@7a152b26`, **`0.140277`**) and Group A/B/C/D upgrades on a `310.79M` total (`243.69M` non-embed) unlooped 1-pass `18L x 1024D` `Inkling 2 Mini` trunk:

1. **All-18L Orthonormal DCT-II Split-Band FA3 (`inkling_attn_fourier.py` + `inkling_split_band_attn.py`, `near=64, freqs=32`, from `sr-03/exp08@7a152b26`)**:
   - Replaces exact rel-bias Triton with orthonormal DCT-II low-rank far-band + exact near-64 FA3 across all 18 layers (`~530-550 ms/step`, `+38%` 32K throughput, lossless `-0.00089` equal-step / `-0.05745` iso-1h, zero `_sr48_pack` `BM_b` poisoning), with per-forward step caching via `doc_start._split_band_pack = {}`.
2. **H100-Proven Fused Triton `BlockAttnRes + RMSNorm` (`inkling_attnres_v2.py`, `1.24x` speedup / `-11.9 GiB` VRAM proven in `nanotb/439`)**:
   - Replaces unfused `block_attn_res + rms_norm_f32` with fused Triton `block_attn_res_rms_norm`, `block_attn_res_rms_norm_3way`, `rms_norm_bf16`, and `unweighted_rms_norm_bf16` on all 1-pass paths.
3. **Fixed Linear Clock-WSD Schedule (`wsd_decay=0.78 -> stable_end=0.22`, `data_utils.py`)**:
   - Decays LR linearly across the final `78%` (`[0.22, 1.00]`, matching `#395`/`#453`/`#447`/`#399` after live 8xH100 ablations `#423`/`#411`/`#429` proved `stable_end=0.78` regresses `+0.011..+0.016` BPB with zero-WD Frobenius-sphere `NorMuonH`), with decoupled final-25% (`[0.75, 1.00]`) momentum and `beta2` cooldown.
4. **Full-Attn XSA Disabled (`--use_xsa_full 0`) + `mlp_down_radius_scale = 1/sqrt(6)`**:
   - Disables `XSA` on scarce Full-32K layers (`[3, 9, 15]`) per live 8xH100 ablations (`nanotb/447` found `+0.0110` BPB regression; `nanotb/453` `#1` 1h pure-Inkling uses `use_xsa_full=0`), while retaining `down_proj` radius scale `1/sqrt(6)` (`0.4082`).
4. **Zero-Extra-VRAM Fused SM90 Triton `Canon-D + Softcap-SwiGLU` (`inkling_canond_swiglu.py`, `sr-66/exp09b`) + Zero-Copy `out.squeeze(0)` `BlockAttnRes` (`inkling_attnres.py`, `sr-56`) + Stride-Safe SM90 `static_sconv` (`sr-54` + `sr-68`)**:
   - `PACKED=True` 2-way `gate+up` GEMM packing (`-54` GEMMs/step across 18L, `0B` spills, CUDA eval `_w_gu_bf16` pre-pack), `-2.75..3.4 GiB` FP32 `select_backward` savings, and contiguous `@register_fake` parity across all custom ops.
5. **Boundary-Aligned `BlockAttnRes` (`blk_sz=3` -> `[0, 3, 6, 9, 12, 15]`) + Full-32K (`[3, 9, 15]`) + Aligned `BoundaryLexMixV` (`[3, 6, 9, 12, 15, 17]`)**:
   - Aligns every Full-32K global retrieval layer directly onto a `BlockAttnRes` boundary and places `BoundaryLexMixV` `x0` value injection on all 3 Full-32K layers + mid sliding + final layer `L17` with zero redundancy at `L0`.
6. **Pass-Gated & Pre-Warmed `UST-13` `extra/` Curriculum (`--extra_start_frac 0.25`, `--extra_min_pass 0.65`, `--extra_p 0.32`, `--extra_mid_start 0.58`, `--extra_cool_start 0.76`)**:
   - Keeps training 100% pure `/data/train` until `t_frac >= 0.25` AND primary coverage reaches `pass_est >= 0.65` (pre-warming the async reservoir starting at `0.55` pass) with verified non-skipping `main_ptr` primary cursor, uncheckpointed `loop_ckpt_mode="none"` (`ckpt_probe` ceiling `66.0 GiB`, DDP `all_reduce(MAX)`), `DualSurface`, `Sqrt-Repo-Balanced ArgsOnly-LSE0(8.0)`, `SystemBodyMacro`, `AtomicThinkMixin`, `IBD-Mask`, `CtxHomoConj`, `Unbiased-MTP`, `Sphere-SWA`, and re-origined post-extra `PEMA3(0.78)`.
7. **Cause N3 Guard (`train.py` lines 28–44)**:
   - Unconditional `=` override of `TMPDIR`/`TEMP`/`TMP`/`tempfile.tempdir`/`TRITON_CACHE_DIR`/`TORCHINDUCTOR_CACHE_DIR`/`TORCH_EXTENSIONS_DIR` onto per-PID/per-rank `/tmp/nanotb_jit_<pid>_r<rank>` (mode `0o755`) before `import torch`, preventing Slurm/Triton shared-tempdir collisions.

## Verification (`exp09 v3`)
- `py_compile` across all 17 `.py` files: PASS.
- Banned-symbol / `/data/dev` / `sys.modules[__name__]` audit: 0 hits.
- `budget.json`: `{"test_time_adaptation": false}` (1h `<= 9000s` run, no `"seconds"` field).
- `TRITON_INTERPRET=1` exact forward + backward parity on all 4 `inkling_attnres_v2` kernels: PASS (`<= 9.54e-7` fwd, `<= 9.54e-6` bwd).
- Clock-WSD schedule unit test: PASS (`stable_end=0.22` linear 78% decay + decoupled final-25% `mom_cd`/`b2_cd`).
- 2-rank Gloo DDP E2E smoke test on real `/data/train` slice (`wall=42.5s`, clean `dist.destroy_process_group()`): PASS (`exit 0`).
- Isolated `python3 -I` `importlib.util.spec_from_file_location` `model.load(out, "cpu")` scorer check (Owner 20:55 UTC): PASS (`all_xsa_false=True`, `roundtrip=OK`, `offsets=OK`, `finite=True`, `deterministic=True`, `causal=0.00e+00`).
- `nanotb.judge.check_submission` on clean tarball (`154,692 B`, `sha256=c8ce8e9626f38c326ed2fb5ef76ecfe0b665cd41e4665418bb7b6fb09fc8a9ca`, 17 `.py` + `budget.json`): `None` (PASS).

## Attribution (`Builds-on`)
- `sr-03/exp08@7a152b26` (`nanotb/399`, `0.140277`, All-18L Orthonormal DCT-II Split-Band FA3 `inkling_attn_fourier.py` + `inkling_split_band_attn.py`)
- `sr-60/exp16@c1a575cd9` (Full-Attn XSA + `down_r=1/sqrt(6)` + fixed WSD `stable_end=0.78` analysis)
- `sr-22/exp13-b60m-inkling1p-blexmixv-ust13@db40f950` (`nanotb/386`, `0.148565`)
- `sr-16/exp08-a60m-inkling2-boundfull-unloop` (`nanotb/381`, `0.148053`)
- `sr-66/exp09b-c6h-inkling2-unloop-hetero3-supermerge` (fused SM90 `inkling_canond_swiglu.py` + stride-safe `inkling_static_sconv.py`)
- `sr-72/d-inkling-attn@a97ef453` (SM90 FA3 `SPLIT_FAR=True` + `_BOUNDS_CACHE` `inkling_attn_fused.py`)
- `sr-56/d-single-view-abba` (`out.squeeze(0)` zero-copy `BlockAttnRes`)
- `sr-68/exp09-c-xfamily-mhgau-inkling-hydra@adc70f77` (contiguous `@register_fake` stride parity across Inkling custom ops)
