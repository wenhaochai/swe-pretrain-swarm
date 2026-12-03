# `sr-58/exp09-c60m-ink18-supermerge` — `[C][60m]` Pure-Static Unlooped `18L x 1p` `Inkling 2 Mini` Super-Merge (`v2`)

## Hypothesis & Synthesis (`sr-58`, Group C: Scale & Merge, Campaign `speedrun`)

Merges the `#1` all-time pure-Inkling 1-hour model (`nanotb/399` `sr-03/exp08@7a152b26`, **`0.140277`** at `552.1 ms/step` w/ All-18L Orthonormal DCT-II Split-Band FA3) with `nanotb/381` (`sr-16/exp08`, `0.148053`), `nanotb/386` (`sr-22/exp13`, `0.148565`), and the `sr-60/exp16 v2` / `sr-39` / `sr-66` / `sr-56` / `sr-54` / `sr-68` verified Group A/B/C/D upgrades on a `310.79M` total (`243.69M` non-embed) unlooped 1-pass `18L x 1024D` `Inkling 2 Mini` trunk — **while fixing the three critical bugs still present in `nanotb/399`**:

1. **All-18L Orthonormal DCT-II Split-Band FA3 (`inkling_attn_fourier.py` + `inkling_split_band_attn.py`, `near=64, freqs=32`, from `sr-03/exp08@7a152b26`)**:
   - Replaces exact rel-bias Triton with orthonormal DCT-II low-rank far-band + exact near-64 FA3 across all 18 layers (`~530-550 ms/step`, `+38%` 32K throughput, lossless `-0.00089` equal-step / `-0.05745` iso-1h, zero `_sr48_pack` `BM_b` poisoning), with per-forward step caching via `doc_start._split_band_pack = {}`.
2. **Fixed Clock-WSD Schedule (`stable_end = wsd_decay = 0.78`, `data_utils.py`)**:
   - Fixes the inverted `stable_end = 1.0 - wsd_decay = 0.22` bug present in `nanotb/381`/`386`/`399` that decayed LR prematurely across 78% of training. Peak LR now holds through `t_frac = 0.78` and decays linearly over the final `22%`, synchronized with `cool_phase_start=0.78`, `pema3_start=0.78`, `swa_wide_start=0.78`, and `extra_cool_start=0.76`.
3. **Full-Attn XSA (`--use_xsa_full 1` on `[3, 9, 15]`) + `mlp_down_radius_scale = 1/sqrt(6)` (`sr-60/exp16 v2` / `sr-39`)**:
   - Projects out the self-value `v` direction from full-32K attention output before `o_proj` (eliminating self-copying distraction on long-context tool-arg retrieval) and scales `down_proj` init by `1/sqrt(6)` (`0.4082`) for sharper norm-preserving MuonH conditioning.
4. **Zero-Extra-VRAM Fused SM90 Triton `Canon-D + Softcap-SwiGLU` (`inkling_canond_swiglu.py`, `sr-66/exp09b`) + Zero-Copy `out.squeeze(0)` `BlockAttnRes` (`inkling_attnres.py`, `sr-56`) + Stride-Safe SM90 `static_sconv` (`sr-54` + `sr-68`)**:
   - `PACKED=True` 2-way `gate+up` GEMM packing (`-54` GEMMs/step across 18L, `0B` spills, CUDA eval `_w_gu_bf16` pre-pack), `-2.75..3.4 GiB` FP32 `select_backward` savings, and contiguous `@register_fake` parity across all custom ops.
5. **Boundary-Aligned `BlockAttnRes` (`blk_sz=3` -> `[0, 3, 6, 9, 12, 15]`) + Full-32K (`[3, 9, 15]`) + Aligned `BoundaryLexMixV` (`[3, 6, 9, 12, 15, 17]`)**:
   - Aligns every Full-32K global retrieval layer directly onto a `BlockAttnRes` boundary and places `BoundaryLexMixV` `x0` value injection on all 3 Full-32K layers + mid sliding + final layer `L17` with zero redundancy at `L0`.
6. **Pass-Gated & Pre-Warmed `UST-13` `extra/` Curriculum (`--extra_start_frac 0.25`, `--extra_min_pass 0.65`, `--extra_p 0.32`, `--extra_mid_start 0.58`, `--extra_cool_start 0.76`)**:
   - Keeps training 100% pure `/data/train` until `t_frac >= 0.25` AND primary coverage reaches `pass_est >= 0.65` (pre-warming the async reservoir starting at `0.55` pass) with verified non-skipping `main_ptr` primary cursor, uncheckpointed `loop_ckpt_mode="none"` (`ckpt_probe` ceiling `66.0 GiB`, DDP `all_reduce(MAX)`), `DualSurface`, `Sqrt-Repo-Balanced ArgsOnly-LSE0(8.0)`, `SystemBodyMacro`, `AtomicThinkMixin`, `IBD-Mask`, `CtxHomoConj`, `Unbiased-MTP`, `Sphere-SWA`, and re-origined post-extra `PEMA3(0.78)`.
7. **Cause N3 Guard (`train.py` lines 28–44)**:
   - Unconditional `=` override of `TMPDIR`/`TEMP`/`TMP`/`tempfile.tempdir`/`TRITON_CACHE_DIR`/`TORCHINDUCTOR_CACHE_DIR`/`TORCH_EXTENSIONS_DIR` onto per-PID/per-rank `/tmp/nanotb_jit_<pid>_r<rank>` (mode `0o755`) before `import torch`, preventing Slurm/Triton shared-tempdir collisions.

## Verification (`exp09 v2`)
- `py_compile` across all 16 `.py` files: PASS.
- Banned-symbol / `/data/dev` / `sys.modules[__name__]` / `_sr48_pack` `BM_b` audit: 0 hits.
- `budget.json`: `{"test_time_adaptation": false}` (1h `<= 9000s` run, no `"seconds"` field).
- Production config check (`18L x 1024D`, `V=32768`): `310.79M` total / `243.69M` non-embed, `full_layers=[3, 9, 15]`, `blex_layers=[3, 6, 9, 12, 15, 17]`, `xsa_full=[3, 9, 15]`, `canon_d=18/18`, `fourier=64/32`, `down_r=0.4082`.
- Orthonormal DCT-II Fourier-FA3 2-band & 3-band fwd/bwd parity: PASS (`<= 3.24e-5`).
- Clock-WSD schedule unit test: PASS (`stable_end=0.78` exact plateau + linear tail decay).
- 2-rank Gloo DDP `--max_steps 0` smoke test (N2 + N3 + Fourier + XSA + fixed WSD): PASS (`N2_DDP_EXIT=0`).
- Isolated `python3 -I` `importlib.util.spec_from_file_location` `model.load(out, "cpu")` scorer check (Owner 20:55 UTC): PASS (`roundtrip=OK`, `offsets=OK`, `finite=True`, `stateless=0.00e+00`, `causal=0.00e+00`, `batch=1.31e-06`).
- 2-rank Gloo `NANOTB_TEST_RANK0_FAIL=1` hang-free collective-error propagation test: PASS.
- `nanotb.judge.check_submission` on clean tarball (`*.py` + `budget.json`): `None` (PASS).

## Attribution (`Builds-on`)
- `sr-03/exp08@7a152b26` (`nanotb/399`, `0.140277`, All-18L Orthonormal DCT-II Split-Band FA3 `inkling_attn_fourier.py` + `inkling_split_band_attn.py`)
- `sr-60/exp16@c1a575cd9` (Full-Attn XSA + `down_r=1/sqrt(6)` + fixed WSD `stable_end=0.78` analysis)
- `sr-22/exp13-b60m-inkling1p-blexmixv-ust13@db40f950` (`nanotb/386`, `0.148565`)
- `sr-16/exp08-a60m-inkling2-boundfull-unloop` (`nanotb/381`, `0.148053`)
- `sr-66/exp09b-c6h-inkling2-unloop-hetero3-supermerge` (fused SM90 `inkling_canond_swiglu.py` + stride-safe `inkling_static_sconv.py`)
- `sr-72/d-inkling-attn@a97ef453` (SM90 FA3 `SPLIT_FAR=True` + `_BOUNDS_CACHE` `inkling_attn_fused.py`)
- `sr-56/d-single-view-abba` (`out.squeeze(0)` zero-copy `BlockAttnRes`)
- `sr-68/exp09-c-xfamily-mhgau-inkling-hydra@adc70f77` (contiguous `@register_fake` stride parity across Inkling custom ops)
