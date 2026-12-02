# Meta-device `MHGAU` construction + `assign=True` in static `model.load`

Claim `f41ec85`, parent `sr-53/macro-static-agreement@b16c18d1`. In `recipe/model.py:load(out_dir, device)`, `MHGAU(cfg["model"]).to(device)` previously constructed all `243,359,710` FP32 parameters (`973.44 MiB` at production `12L × 1024D, mlp_dim=2048, V=32768`) on CPU, initialized them twice (module default initializers followed by `reset_parameters()` `trunc_normal_` rejection sampling), and moved them to `device`—only for `load_state_dict(sd)` to immediately overwrite every parameter from `model.pt`. Judge `nanotb.score.worker` executes `load_model` **twice per worker across all 8 ranks** (Phase 1 `M_tok` for tokenize/detokenize/offsets, deleted before Phase 2 reloads `M` for scoring), paying `16 ×` redundant CPU parameter initializations and `16 × 973 MiB` H2D copies inside `score_seconds`.

## Change (`sr-53/macro-static-trunk/recipe/model.py` only)
1. Add `init_weights: bool = True` default to `MHGAU.__init__` so training construction `M.MHGAU(mcfg)` preserves identical parameter values and global `torch.get_rng_state()` advancement.
2. In `load(out_dir, device)`:
   - Construct `with torch.device("meta"): model = MHGAU(cfg["model"], init_weights=False)`.
   - Load `sd = torch.load(..., map_location=dev)`, normalize any tensor whose `(device, dtype, is_contiguous)` differs from `(dev, torch.float32, True)`, and attach directly via `model.load_state_dict(sd, assign=True)`.
   - Materialize the two `persistent=False` scalar buffers (`_const_one`, `_const_zero`, used by `TK._GGPostPreFusedFn.apply` on the H100 Triton fast path and absent from `state_dict()`) directly onto `dev`.

## Verification (local CPU diagnostic; not a dev result)
Verified against unmodified `b16c18d1:sr-53/macro-static-trunk/recipe`:
- Default `MHGAU(cfg)` constructor produces byte-identical parameters, buffers, and post-init `torch.get_rng_state()`.
- Optional architecture variants (`mlp_dim=0`, `unet_skips=False`, `use_ssmax=True`, `use_ptr_sink=True`, `use_holo=False`, `use_ctw_isocopy=False`, `use_recency=False`) and deliberately perturbed `BF16` non-contiguous `state_dict` entries load to byte-identical `float32` contiguous tensors with zero `is_meta` parameters or buffers.
- Full `243,359,710`-parameter production `CONFIG` (`12L × 1024D, mlp_dim=2048, V=32768`, train-only fitted `CopyTikTok`):
  - Zero `is_meta` parameters or buffers; byte-identical parameter/buffer bytes, shapes, dtypes, strides, `requires_grad`, distinct `data_ptr`s, and `_refresh_packed_bf16()` packed views.
  - Byte-identical `M.logits` (`(2, 32, 32768)` with internal `eos_id` and `eot_id`) in both FP32 and `NANOTB_CPU_BF16_TEST=1`.
- Complete unchanged `nanotb.score.worker` + `aggregate` (`stateless=True`, `causal=True`, `tta=False`, `max_window=512`) on 2 train-only sessions (`3,022` tokens, `9,310,170`-param `4L × 128D, V=32768` checkpoint): zero roundtrip/offset failures, `causal max_diff = 0.0`, non-skipped `stateless max_diff = 0.0`, and identical `bytes*`, `bits*`, and `bpb*` (`bpb_tool_args = 4.004803280364301`).

Six alternating-order pairs per scenario (medians; cumulative positive ATen CPU self-allocation bytes from a separate `torch.profiler` pass on single `load()`, not peak RSS or GPU HBM):

| Scenario | Positive ATen CPU self-alloc | Elapsed parent → candidate (ms) | Wins | Process CPU parent → candidate (ms) | Wins |
|---|---:|---:|---:|---:|---:|
| Production `243.36M` single `load()` | 2800.23 → 14.81 MB (`2670.51 → 14.13 MiB`) | 2982.79 → 309.21 (`9.65×`, `-2673.58`) | 6/6 | 2945.31 → 307.16 (`9.59×`, `-2638.15`) | 6/6 |
| Production `243.36M` Judge 2-phase double-load | — | 6087.06 → 626.92 (`9.71×`, `-5460.13`) | 6/6 | 5867.56 → 615.39 (`9.53×`, `-5252.18`) | 6/6 |
| Full `nanotb.score.worker` (`9.31M`, 2 train sessions, 3022 toks) | — | 2834.15 → 2643.17 (`1.07×`, `-190.98`) | 5/6 | 2793.40 → 2599.36 (`1.07×`, `-194.04`) | 6/6 |

Keep as a high-yield post-`static-scan-900` scorer/loader candidate (`~5.3 s` per-worker CPU init overhead eliminated across Judge's two `load_model` phases at `243.36M` scale). Neither active Job 4 (`static-control-900`) nor staged `static-scan-900` was modified.

Reproduce: `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 RAYON_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false CUDA_VISIBLE_DEVICES='' python3 -IB check.py`.
