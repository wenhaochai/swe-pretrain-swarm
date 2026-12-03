# `sr-58/exp09-c60m-ink18-supermerge` — `[C][60m]` Pure-Static Unlooped `18L x 1p` `Inkling 2 Mini` Super-Merge

## Hypothesis & Synthesis (`sr-58`, Group C: Scale & Merge, Campaign `speedrun`)

Merges the top two pure-Inkling 1-hour models (`nanotb/381` `sr-16/exp08` at `0.148053` and `nanotb/386` `sr-22/exp13` at `0.148565`) with six orthogonal verified Group A/B/C/D upgrades on a `310.79M` total (`243.69M` non-embed) unlooped 1-pass `18L x 1024D` `Inkling 2 Mini` trunk:

1. **SM90 FA3 `SPLIT_FAR=True` + `_BOUNDS_CACHE` (`inkling_attn_fused.py`, `sr-72@a97ef453`)**:
   - Replaces FA2 `inkling_split_band_attn.py` with the Hopper WGMMA FA3 (`kernels-community/flash-attn3`) split-far kernel + exact step-cached document bounds (`+10-15%` 32K step throughput).
2. **Zero-Copy `out.squeeze(0)` BlockAttnRes (`inkling_attnres.py`, `sr-56`)**:
   - Eliminates `-2.75..3.4 GiB` of FP32 `select_backward` copies/rank/step while keeping exact `0.0` numerical equivalence.
3. **Repaired Stride-Safe SM90 `static_sconv` (`inkling_static_sconv.py`, `sr-54@2d4ebbd38` + `sr-66` / `sr-68` contiguous `@register_fake`)**:
   - Restores dedicated SM90 Triton `static_sconv` with strictly contiguous `torch.empty((N, C))` allocations and contiguous `@register_fake` metadata across all custom ops (`inkling_static_sconv.py`, `inkling_canond_swiglu.py`, `inkling_sconv.py`).
4. **Zero-Extra-VRAM Fused SM90 Triton `Canon-D + Softcap-SwiGLU` (`inkling_canond_swiglu.py`, `sr-66/exp09b`)**:
   - `PACKED=True` 2-way `gate+up` GEMM packing (`-54` GEMMs/step across 18L), `0B` SM90 `.local` spills, `-0.04764` cal BPB across `2/2` seeds, plus zero-diff CUDA eval `_w_gu_bf16` pre-pack inside `meta`-device `load()`.
5. **Boundary-Aligned `BlockAttnRes` (`blk_sz=3` -> `[0, 3, 6, 9, 12, 15]`) + Full-32K (`full_attn_offset=3` -> `[3, 9, 15]`) + Aligned `BoundaryLexMixV` (`[3, 6, 9, 12, 15, 17]`)**:
   - Aligns every Full-32K global retrieval layer directly onto a `BlockAttnRes` boundary (matching `#1` Inkling `nanotb/381` `sr-16/exp08`) and places `BoundaryLexMixV` `x0` value injection on all 3 Full-32K layers + mid sliding + final layer `L17` with zero redundancy at `L0`.
6. **Pass-Gated & Pre-Warmed `UST-13` `extra/` Curriculum (`--extra_start_frac 0.25`, `--extra_min_pass 0.65`, `--extra_p 0.32`, `--extra_mid_start 0.58`, `--extra_cool_start 0.76`)**:
   - Keeps training 100% pure `/data/train` until `t_frac >= 0.25` AND primary coverage reaches `pass_est >= 0.65` (pre-warming the async reservoir starting at `0.55` pass), eliminating `<1` epoch primary starvation (`nanotb/386`'s `0.57`-pass bottleneck) while automatically scaling to full `[0.25, 0.76]` midtrain at `2.5h`/`6h` budgets. Preserves `sr-22/exp13`'s uncheckpointed `loop_ckpt_mode="none"` (`ckpt_probe` ceiling `66.0 GiB`), `DualSurface`, `Sqrt-Repo-Balanced ArgsOnly-LSE0(8.0)`, `SystemBodyMacro`, `AtomicThinkMixin`, `IBD-Mask`, `CtxHomoConj`, `Unbiased-MTP`, `Sphere-SWA`, and re-origined post-extra `PEMA3(0.78)`.

## Verification
- `py_compile` across all 14 `.py` files: PASS.
- Banned-symbol / `/data/dev` / `sys.modules[__name__]` audit: 0 hits.
- `budget.json`: `{"test_time_adaptation": false}` (1h `<= 9000s` run, no `"seconds"` field).
- Production config check (`18L x 1024D`, `V=32768`): `310.79M` total / `243.69M` non-embed, `full_layers=[3, 9, 15]`, `blex_layers=[3, 6, 9, 12, 15, 17]`, `canon_d=18/18`.
- 2-rank Gloo DDP smoke test (`train.py --data <root>`) + isolated `python3 -I` `importlib.util.spec_from_file_location` `model.load(out, "cpu")` scorer check: PASS (`roundtrip=OK`, `offsets=OK`, `finite=OK`, `stateless=0.00e+00`, `causal=0.00e+00`, `batch=1.91e-06`).
- 2-rank Gloo `NANOTB_TEST_RANK0_FAIL=1` hang-free collective-error propagation test: PASS (both ranks exit `1` cleanly in `<2s` after rank-0 raise).

## Attribution (`Builds-on`)
- `sr-22/exp13-b60m-inkling1p-blexmixv-ust13@db40f950` (`nanotb/386`, `0.148565`)
- `sr-16/exp08-a60m-inkling2-boundfull-unloop` (`nanotb/381`, `0.148053`)
- `sr-66/exp09b-c6h-inkling2-unloop-hetero3-supermerge` (fused SM90 `inkling_canond_swiglu.py` + stride-safe `inkling_static_sconv.py`)
- `sr-72/d-inkling-attn@a97ef453` (SM90 FA3 `SPLIT_FAR=True` + `_BOUNDS_CACHE` `inkling_attn_fused.py`)
- `sr-56/d-single-view-abba` (`out.squeeze(0)` zero-copy `BlockAttnRes`)
- `sr-68/exp09-c-xfamily-mhgau-inkling-hydra@adc70f77` (contiguous `@register_fake` stride parity across Inkling custom ops)
