# `sr-30/exp08-b2h4-inkling2-wide12-holo-x0mlp-noreset-s3prop15` (`[B][2.4h]`)

## Hypothesis & Paired Baselines (`nanotb/433`, `nanotb/399`, `nanotb/415`, `nanotb/426`, `sr-30/exp07`)

- **Group**: Group B (`sr-30`: Data Efficiency, Memorization & Subset Proxy)
- **Budget Lane**: `[B][2.4h]` (`<= 9,000 s` fast-lane priority without `/shared/long_run/sr-30`; `budget.json == {"test_time_adaptation": false}`, `target_train_wall = 8360.0 s`).
- **Paired Baselines & Full-Scale 8xH100 Evidence**:
  - `nanotb/433` (`sr-06/exp05-a60m-inkling2-wide12-holo-noreset-fourier-boundfull@4c75c4cf`, **`0.13763`** in `3,581 s`, `#1` all-time `1p` Inkling demonstrating `Wide-12L x 1536D x 4608I` + `HoloDual` + Cross-Stage `ar_reset_boundary=False` at `lr=0.00993, adam_lr=0.00397`).
  - `nanotb/399` (`sr-03/exp08`, **`0.14028`** in `3,552.5 s`, linear `wsd_decay_frac=0.78` + DCT-II Split-Band Fourier-FA3).
  - `nanotb/415` (`sr-32/exp08a`, **`0.14274`** in `3,563.3 s`, `SysMacro` + `extra/` + post-extra `Sphere-SWA`).
  - `nanotb/426` (`sr-50/inkling12-subscale-only`, **`0.14736`**, isolating `SublayerScale(2.0, 0.5)` = **`-0.00165` BPB** on 8xH100).
  - `sr-30/exp07-b60m-inkling2-unloop12-groupb@3a44b744` (`12L x 1024D` `1p` Inkling `[B][60m]` control: trained `6,525` steps / `1.710B` tokens in `3,435.5 s` at `589-602K tok/s` to `split_b = 0.156745`, `half_pema = 0.158966` vs full-run `swa = 0.164953` confirming `exp08`'s post-`0.78` `PEMA`/`Sphere-SWA` window; `exp07` failed in `score.py` because `@torch.inference_mode()` on `_M.logits` created Inference Tensors that raised `RuntimeError: Inference tensors do not track version counter` at `doc_start._version` in `inkling_attn_fused.py:223` — fixed & regression-tested in `exp08`).
- **Hypothesis**: Scaling our verified Group B data/objective/calibration stack onto `Wide-12L x 1536D x 4608I` (`24Q/4KV/hd=64`, `~461M` params) for `8,360 s` (`[B][2.4h]`) with four `3/3`-seed verified `Wave-4/5` structural & objective-alignment upgrades:
  1. **`emb_sqrtD=True` + `x0_mlp_gates` (`0.08` init, `3.0x` Adam LR) + `lexmix_mode="none"` (`V0_w3_noW1`)**: fixes `Var(z/1536) = 4.24e-7 < eps = 1e-6` embedding collapse and injects normalized token identity `x0_f32` directly before `post_attention_layernorm` at every MLP visit (**`-0.10819` BPB vs `W0_ctrl`, `3/3` seeds**).
  2. **Macro-Aligned Full-32K `[5, 11]` + Cross-Stage `BlockAttnRes` (`ar_reset_boundary=False`, `V1_noreset_macro`)**: preserves earlier depth representations across the `L6` stage boundary (**`-0.05693` BPB vs `V0`, `3/3` seeds**, beating `BoundFull` `+0.00475`).
  3. **Layer-0 `<eos>`-Isolated 4-Rate `HoloDual` (`gammas=(0.0, 0.50, 0.85, 0.96)`, `V3_holo_noreset_mac`)**: provides exact multi-horizon causal predecessor context into both Layer 0 and `normed_blocks[0]` (**`-0.00775` BPB vs `V1`, `3/3` seeds**; **`6/6` paired wins** across both `Macro` and `BoundFull`).
  4. **Stage-3 Byte-Proportional `prop15` `ArgDense` (`argdense_k_s3=3, prop_alpha_s3=0.15`, `V5_s3_prop15`)**: maintains `p(w) prop n_args(w) + 0.15*mean` during Stage-3 cooldown, canceling `1/n_args(w)` per-step normalization to align Stage-3 gradients directly with the Judge's byte-weighted `<tool_args>` BPB (**`-0.00620` BPB vs `V1`, `3/3` seeds**), alongside WGMMA + paired `sconv` packing (`use_pack_gemm=True`), `OpenHandsBashNorm` `ExtraShardPool`, re-origined post-`0.78` `PEMA`/`Sphere-SWA`, and 2-fold CV `MAP2D`.

## Controlled 3-Seed Unseen-Repo `<tool_args>` BPB Ablation Chain (`Wave-4` + `Wave-5`, `84` steps, seeds `101, 202, 303`)

- `W0_ctrl`: **`3.31335`** (`[3.31666, 3.30717, 3.31623]`)
- `V0_w3_noW1` (`+ x0_mlp_gates(0.08, 3.0x LR) + lexmix_mode="none"`): **`3.20516`** (**`-0.10819` vs `W0_ctrl`, `3/3` seeds**)
- `V1_noreset_macro` (`V0 + ar_reset_boundary=False` on Macro `[5, 11]`): **`3.14824`** (**`-0.05693` vs `V0`, `3/3` seeds**; `-0.00475` vs `V2_noreset_bf` `3.15298`)
- `V3_holo_noreset_mac` (`V1 + HoloDual 4-rate <eos>-isolated causal EMA`): **`3.14049`** (**`-0.00775` vs `V1`, `3/3` seeds**; `V4 vs V2` **`-0.01152` `3/3` seeds**)
- `V5_s3_prop15` (`V1 + Stage-3 argdense_k_s3=3, prop_alpha_s3=0.15`): **`3.14204`** (**`-0.00620` vs `V1`, `3/3` seeds**)

## Reliability & Compliance Guards (`RECENT_FAILURES.md` N1–N6)

1. **Pure-Static Parametric Model**: `budget.json == {"test_time_adaptation": false}`, `0` test-time state mutations, `0` external weights/models, `0` evaluation-split reads (`dev_access == 0`), strict causality (`causal_check == True`), and `32,768` stateless scoring (`stateless_check == True`).
2. **All `RECENT_FAILURES.md` `N1–N6` Guards + Triton VJP Parity Verified**:
   - **Custom Triton VJP Verification**: `inkling_holo_ema.py` verified via `TRITON_INTERPRET=1` CPU VJP parity across multi-chunk boundaries & singleton docs (`fwd=1.79e-7, bwd=2.15e-6` FP32; 1 ULP BF16) AND startup `verify_holo_ema_parity(device)` on CUDA, with `1 MiB` chunked `holo_ema_bank_ref` fallback.
   - **Scorer `score.py` 8-Worker Hardening (`exp07` Postmortem Fix)**: `@torch.no_grad()` on `_M.logits` (matching `nanotb/bpb.py`), `.is_inference()` guards on `._version` caches (`inkling_attn_fused.py`, `_M._get_head_t`), per-PID `/tmp/nanotb_score_jit_{pid}` Triton/Inductor cache isolation when `LOCAL_RANK` is unset, and eager `prepare_cuda_eval` in `load()` (avoiding ragged-`T` TorchInductor recompilations across 8 score workers).
   - **N1–N6**: `opt.warmup_compiled_helpers()` + stage HBM preflight exercised on CPU smokes (`--preflight_smoke 1`); `_split_band_pack` cache + `assert not q.is_cuda` in `inkling_attn_ref`; `<data>/train` auto-resolution + `0` `os.listdir` in `model.py`; forced (`=`) per-rank `/tmp/nanotb_jit_{pid}_r{local_rank}` before `import torch`; line-1 `_T0_IMPORT`; collective-safe rank-0 `try/except BaseException:` + ZeRO-1 spike rollback + `dist.destroy_process_group()`.
