# sr-59 `exp10b-nextt-inkling2-fourier-60m` (`[C][60m]`)

## Goal
Validate on 8xH100 (60m budget, pure-trunk, `test_time_adaptation=false`, zero `/shared/long_run/` lock) the exact hardened `M2` **1-Pass NextT Inkling 2 Mini (`18L x 1024D x 3072I`, `317.31M` params)** trunk destined for `[C][6h]` `exp11` (`cross_family_k3`), after fixing all 4 CUDA/Inductor/eval bugs uncovered in the `Job 5` (`nanotb/448`) postmortem.

## Key Architecture & Fixes
- **Trunk**: `Inkling 2 Mini` (`loop_num_passes=1`, `5:1` sliding-1024 : full, K/V short conv, `RelLag-1024`, Block AttnRes `n=3`, `Canon-D`, `XSA=all`, `Smear`, `CanonEmb`, `SublayerScale`, `BoundaryLexMixV (use_x0_ve=1)`, `x0_gates(0.25)`, disjoint-prime `HydraOut234PerNorm (dim=64)`).
- **Attention**: All-Layer Orthonormal DCT-II **`Fourier-FA3`** (`near=64, freqs=32`, verified 2/2 in `I22`: `-0.01104` BPB equal-steps, `-0.11122` BPB H100 iso-wall).
- **Boundary Reset (`I23`)**: Kept `ar_reset_boundary=True` (`--ink_ar_reset_boundary 1`). On our exact `x0_gates(0.25) + BoundaryLexMixV + HydraOut234PerNorm` stack, disabling reset regressed seed 101 by `+0.02863` BPB (`1.46725` vs `1.43862`).
- **4 Bug Fixes over `exp10` (`nanotb/448`)**:
  1. `inkling_static_sconv.py` & `inkling_dyn_sconv.py`: replaced `torch.empty_like`/`zeros_like` in real kernels and all `@register_fake` functions with contiguous `torch.empty`/`torch.zeros` (eliminated the non-contiguous `kv_raw` stride `(1808,1)` vs `(512,1)` Inductor OOB pointer crash at `step=0`).
  2. `inkling_split_band_attn.py`: computed `BM_b=32` backward tile bounds unconditionally in `_get_step_meta` (previously gated on `torch.is_grad_enabled()`).
  3. `inkling_attn_fourier.py`: added `@torch.inference_mode(False)` to `_get_band_flash_spec`.
  4. `model.py` & `train.py`: added `uncompiled_inkling_blocks()` around `eval_docs_tool_args_bpb` and restricted `ink_auto_ckpt` recovery to `torch.cuda.OutOfMemoryError` only (clean multi-rank abort on non-OOM).
- **Schedule**: `1-sqrt(0.65)` WSD, `stage3_double=0`, uncapped logits (`logit_softcap=0`), `extra_mix_prob=0.40 (0.52->0.70)`, `pema_start=0.77`, `swa_start=0.84`, `target_train_wall=3460.0s`, `budget.json={"test_time_adaptation": false}`.

## Gate 3 Verification
- `py_compile`: PASS
- Compliance scan (`0` banned identifiers / `/dev/shm` / `/data/dev` / `sys.modules[__name__]`): PASS
- `TRITON_INTERPRET=1` `torch.library.opcheck` (`static_sconv`, `dyn_sconv`, `canond_swiglu` contig & non-contig + FP32 parity `<= 1.24e-05`): PASS
- 2-rank Gloo DDP smoke (`single_inkling24`, `L=6`, 4 steps + eval + SWA + ckpt save): PASS (`26.4s`, exit 0)
- Isolated `python3 -I -B` judge-load (`NANOTB_CPU_BF16_TEST=1`): PASS (`shape=(1,46,896)`, lossless roundtrip, stateless, `causal_diff=0.00e+00`)
- `nanotb.judge.check_submission`: PASS (`None`), tarball `180682` bytes (`177 KiB`).
