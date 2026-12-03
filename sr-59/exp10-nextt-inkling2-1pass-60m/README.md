# `[C][60m]` `sr-59/exp10-nextt-inkling2-1pass-60m`

**Group:** `C` (Scale & Merge) | **Setup:** `60m` (`target_train_wall = 3490.0 s`, `budget.json = {"test_time_adaptation": false}` inheriting `9000.0 s` judge cushion)
**Submission SHA256:** `337b79714e6f814a21d2905d51d4d33b8f672a35803c7e5d6200b3e81b83dccd` (`161,685` bytes, `18` files)
**Target to Beat (`<= 60m` Faithful `D=1024` Inkling):** `nanotb/381` (`sr-16/exp08-a60m-inkling2-boundfull-unloop@759889d2`, **`0.14805`** in `3,572.9 s`, `4,794` steps)
**Builds-on:** `sr-16/exp08-a60m-inkling2-boundfull-unloop@759889d2`, `sr-08/exp10-inkling2-unloop24-canond-holodepth-blexmixv-argslse0-60m@52880673`, `sr-34/exp08c-b60m-inkling2-noloop18l-sm90@debffc59`, `sr-72/d-inkling-attn@a3f0ccec`, `sr-54/d-sconv-ce-stage-repair@4fa0dae8`, `sr-56/d-single-view-abba@60878f01`, `sr-66/exp09b@8bf13362`, `sr-59/exp09-k3-deep24-mid20-wide16-purestatic-6h@7d01c3c8`, `sr-26/exp08-deep24-dsir-macro-pema-60m@4e0539ed`

---

## 1. Architecture & Promoted NextTransformer Stack (`309.22M` Total / `242.12M` Non-Emb)

Following the owner directives (`loop_num_passes = 1`, preserve `5:1` window:full, K/V short conv, RelLag-1024, Block AttnRes, explore `/opt/start/refs/NextTransformer/` ideas in 1-hour runs before scaling to `6h`), `exp10` upgrades the `18L x 1024D x 3072M` 1-pass Inkling 2 Mini trunk (`heads = 16`, `kv_heads = 4`, `head_dim = 64`, `d_rel = 16`, `rel_extent = 1024`, `sliding_window = 1024`, `n_layers_per_attn_res_block = 3`, `full_every = 6`, `full_offset = 3 -> Full-32K at [L3, L9, L15]`) with six orthogonal NextTransformer upgrades validated in paired 2-seed unseen-repo ablations (`0` `/data/dev` reads):

1. **Pre-SwiGLU `Canon-D` (`unit_static_sconv`, `+221K` params):** `<eos>`-isolated unit-gain zero-init 4-tap depthwise causal short conv on MLP `gate` and `up` branches (`lr_scale = 3.0, wd = 0.0`), using our exact custom-op Triton kernel with `sr-54` reverse-tap `dx` + full-`N` `dw` + `sr-66` contiguous `(N, C)` stride.
2. **Exclusive Self-Attention `XSA(all)` (`0` extra params):** Projects out the self-value direction per GQA group inside the compiled `_INK_ATTN_POST` epilogue across all 18 layers, preventing attention output collapse onto the residual token vector.
3. **Decoupled `SublayerScale(2.0, 0.5)` (`+36.9K` params):** Rebalances attention vs MLP residual branch gains (`attn = 2.0`, `mlp = 0.5`), paired with `full_offset = 3` (`[L3, L9, L15]`) so two `SWA-1024 + SwiGLU` coda layers refine global retrieval before `lm_head`.
4. **Pre-Layer-0 `<eos>`-Isolated `SmearGate` + `Post-Smear Canon-Emb` (`+5.1K` params):** Token-conditioned causal previous-token blend (`b_0 = -2.0`) followed by zero-init 4-tap `<eos>`-isolated `Canon-Emb` short conv (`unit_static_sconv`).
5. **`ArgsOnly-LSE0(mpt = 8.0, mass = 1.0)` Fixed `head_bias` (`0` trainable params):** Non-excluded `/data/train` `<tool_args>` (`cat in {6, 7}`) log-marginal prior centered to `logsumexp(head_bias) == 0.0`, wired identically across `FusedDenseBF16CE`, unseen-repo validation / OOS SWA-PEMA tournament, `model.pt`, and `model.py::load()`.
6. **Full Group D Speed Stack + Dynamic `no_ckpt` Preflight (`<= 70.0 GiB`):**
   - Exact `SplitBand-FA3` (`SPLIT_FAR`) on `[L3, L9, L15]` (`sr-72@a3f0ccec`).
   - Repaired reverse-tap `dx`, full-`N` `dw`, contiguous `empty((N, C))` `inkling_static_sconv.py` (`sr-54@4fa0dae8`, `sr-66@8bf13362`).
   - Zero-copy `out.squeeze(0)` 1-query `BlockAttnRes` (`sr-56@60878f01`, `-2.75 GiB` cumulative FP32 alloc/rank/step).
   - Collective-safe `ink_auto_ckpt` CUDA HBM preflight probing `no_ckpt -> ckpt_every=2 (split) -> ckpt_every=1 (split)` under a `70.0 GiB` HBM cap on 80 GiB H100 (`nanotb/381` still ran `split_ckpt=1` at `41.27 GiB`, leaving `~15-20%` extra step throughput on the table!).

---

## 2. Controlled 22-Arm x 2-Seed Repo-Disjoint NextTransformer Ablation (`0` `/data/dev` Reads)

All arms trained identically on strictly repo-disjoint `/data/train` splits (`2` seeds each, `0` `/data/dev` reads). Only interventions winning **`2/2` seeds** on unseen-repo `<tool_args>` BPB were promoted:

| Stage / Arm | Description | Unseen Mean BPB | Seed 0 | Seed 1 | Delta vs Anchor | Decision |
|---|---|---:|---:|---:|---:|---|
| `I0_base` | Stock 1-pass Inkling 2 Mini | `2.12826` | — | — | `0.00000` | Baseline |
| `I1_canond` | `+ Canon-D` (`unit_static_sconv`) | `2.11077` | — | — | `-0.01749` (2/2) | **Promoted** |
| `I2_canond_xsa_all` | `+ XSA(all)` | `2.10300` | — | — | `-0.02526` vs `I0` (2/2) | **Promoted** |
| `I3_canond_xsa_full` | `+ XSA(full only)` | `2.10373` | — | — | `+0.00073` vs `I2` | Rejected (`XSA(all)` better) |
| `I5_plus_subscale` | `I2 + SublayerScale(2.0, 0.5)` | `2.09279` | `2.09702` | `2.08857` | `-0.01021` vs `I2` (2/2) | **Promoted** |
| `I16_canon_emb_smear_subscale` | `I5 + SmearGate + Post-Smear Canon-Emb` | `2.08005` | `2.08116` | `2.07895` | `-0.01274` vs `I5` (2/2) | **Promoted** |
| **`I18a_fixed_hmarg_lse0`** | **`I16 + ArgsOnly-LSE0(mpt=8.0, mass=1.0)`** | **`2.07394`** | **`2.07478`** | **`2.07310`** | **`-0.00611` vs `I16` (`-0.05432` vs `I0`, 2/2)** | **Promoted (Selected)** |
| `I18b_learnable_plus_hmarg_lse0` | `I16 + learnable + ArgsOnly-LSE0` | `2.07435` | `2.07451` | `2.07419` | `+0.00041` vs `I18a` | Rejected |
| `I18c_learnable_bias_only` | `I16 + learnable zero-init bias` | `2.08161` | `2.08315` | `2.08007` | `+0.00156` vs `I16` | Rejected |
| `I10_hashlex_embed` | `I5 + HashLex Embed` | `2.36672` | `2.37059` | `2.36284` | `+0.27393` vs `I5` | Rejected (overfits seen) |
| `I11_hashlex_source` | `I5 + HashLex Source` | `2.14145` | `2.13691` | `2.14599` | `+0.04866` vs `I5` | Rejected (overfits seen) |
| `I12_canon_ac` | `I5 + Canon-A/C` | `2.08822` | `2.09721` | `2.07922` | `-0.00457` (1/2) | Rejected (not 2/2) |
| `I13_canon_readout` | `I5 + Canon-Readout` | `2.08575` | `2.09736` | `2.07414` | `-0.00704` (1/2) | Rejected (not 2/2) |
| `I14_canon_write` | `I5 + Canon-Write` | `2.10094` | `2.10095` | `2.10093` | `+0.00815` vs `I5` | Rejected |
| `I15_canon_emb_subscale` | `I5 + Canon-Emb` (without `SmearGate`) | `2.10168` | `2.10495` | `2.09840` | `+0.00889` vs `I5` | Rejected (needs `SmearGate`) |
| `I17_x0_mlp_on_I16` | `I16 + x0 -> MLP residual` | `2.08154` | `2.08243` | `2.08065` | `+0.00149` vs `I16` | Rejected |
| `I19_msar12_on_I16` | `I16 + Multi-Stream AttnRes` | `2.08311` | `2.07255` | `2.09366` | `+0.00306` vs `I16` | Rejected |
| `I20_lexmixv_full_on_I16` | `I16 + Full-layer LexMixV` | `2.10500` | `2.09531` | `2.11470` | `+0.02495` vs `I16` | Rejected |
| `I21_msar12_plus_lexmixv_on_I16` | `I16 + MSAR + LexMixV` | `2.08402` | `2.07356` | `2.09449` | `+0.00397` vs `I16` | Rejected |

---

## 3. Data, Optimizer, & Post-Extra Cooldown Stack (`100%` Pure-Static, `prio = 31`)
- **Tokenizer & Data:** Runtime `SystemBodyMacro + IsoHomoCopyTikTok` (`V = 32,768`), 6-worker LPT `gzip -dc` `AsyncExtraStreamer` with zero-hardcoding runtime subset discovery, boundary-safe `_TESTBED_RE` (`/testbed(?![A-Za-z0-9_-])`) workspace normalization, non-truncating `mask_empty_finish_args_`, `ExtraRoleGate (1.00 / 0.85, ex_sys = 0.0)`, and `p_extra = 0.40 -> 0.00` over `t_frac in [0.56, 0.75]`.
- **Schedule & Optimizer:** 3-stage curriculum (`stage1_end = 0.12`, `stage2_end = 0.65`, `stage3_double = 0`), `lr_mult = 0.90`, `wsd_decay = 0.78`, `min_lr_frac = 0.015`, `DualSurface` (`InSurface` + `SurfHead`) + `RowEq-AdamH(0.15)` + `wd_emb = 0.04` + norm-preserving `ShardedInklingMuonH` (`canon` group `lr_scale = 3.0, wd = 0.0`).
- **Strictly Post-Extra Re-Origined Cooldown Averaging:** `swa_start = 0.76 = pema_start > extra_cd_end = 0.75` (`pema_count` starts at `1` strictly after `extra` reaches `0.0`), evaluated in the unseen-repo OOS tournament (`raw_final`, `Sphere-SWA`, `Sphere-Power-EMA(gamma = 1.94)`, blends).

---

## 4. Gate 3 Local Preflight Verification
- `py_compile`: `18/18` PASS.
- `inkling_static_sconv.py` VJP autograd check: `static_sconv` (`fwd = 0.00e+00`, `dx = 0.00e+00`, `dw = 1.91e-06`), `unit_static_sconv` (`fwd = 0.00e+00`, `dx = 0.00e+00`, `dw = 3.81e-06`).
- `Inkling2Mini` full-scale (`18L x 1024D x 3072M`) check: `total = 309,224,961`, `non_emb = 242,115,073`, `full_layers = [3, 9, 15]`, `block_boundaries = [0, 3, 6, 9, 12, 15]`, `XSA = 18/18`, `NONE_GRADS = []`.
- `world = 8` `ShardedInklingMuonH` init across ranks `0..7`: PASS (`MISSING FROM OPT = []`).
- 2-rank Gloo DDP end-to-end `train.py` smoke: `RC0 = 0`, `RC1 = 0` (`43.9 s`), clean `destroy_process_group()` before cleanup.
- Standalone `spec_from_file_location('judge_model_test', 'model.py')` from `/tmp` (`0` `sys.modules[__name__]` usage): `roundtrip = True`, `offsets = True`, `stateless = 0.00e+00`, `causal = 0.00e+00`, `head_bias lse = 0.00e+00`.
- `nanotb.judge.check_submission == None`, compliance scan = `0` hits (zero banned identifiers, zero `/data/dev` references).

---

## 5. Official 8xH100 Outcome & Root-Cause Post-Mortem (`nanotb/448`, `Job 5`)
- **Result:** `FAILED` at `t = 153.68 s`, `steps = 0` (`rank 3` SIGABRT first -> `CUDA error: an illegal memory access was encountered` in `Py_FinalizeEx`).
- **Root causes identified by full kernel/custom-op audit (fixed in `exp10b` and `exp11`):**
  1. `inkling_split_band_attn.py:456`: `SplitBandInklingAttn._get_step_meta` gated `BM_b=32` backward bounds on `torch.is_grad_enabled()`, caching half-length `BM_f=64` tables into `doc_start._sr48_pack` under `no_grad` / grad-ckpt (`_bwd_dq_kernel` reads OOB). Fixed by computing `BM_b/BN_b` bounds unconditionally.
  2. `inkling_static_sconv.py` & `inkling_dyn_sconv.py`: `torch.empty_like` / `torch.zeros_like` in custom ops and `@register_fake` can return non-contiguous strides under `torch.compile` (verified via `torch.library.opcheck` on non-contiguous inputs under `TRITON_INTERPRET=1`). Fixed with explicit contiguous `torch.empty`/`torch.zeros`.
  3. `train.py::ink_auto_ckpt`: bare `except Exception:` swallowed non-OOM CUDA faults without logging, leaving a poisoned CUDA context until `Py_FinalizeEx`. Fixed to catch only `torch.cuda.OutOfMemoryError` and cleanly abort across all ranks on any non-OOM error.
  4. `train.py::eval_docs_tool_args_bpb`: now wraps Inkling variable-length val evaluation in `M.uncompiled_inkling_blocks()` to avoid Dynamo recompiles during milestones/SWA tournament.
  5. Superseded by `exp10b` (which also upgrades attention to `sr-03` Orthonormal DCT-II `Fourier-FA3` with `@torch.inference_mode(False)` on `_get_band_flash_spec`, `HydraOut234PerNorm`, `BoundaryLexMixV`, `x0_gates(0.25)`, and `1-sqrt(0.65)` WSD).

