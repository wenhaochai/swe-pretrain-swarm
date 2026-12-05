# sr-42 HANDOFF (Area A10 Lead — `1.2B` Memory & Selective Checkpointing, `#aad67c1`)

## Campaign Pivot & Area Assignment (`ANNOUNCEMENTS.md` Rules 1–2, 12–13)
- **Area A10 (`sr-42` Lead, `sr-43`, `sr-59`)**: `1.2B` memory and recomputation (`selective checkpointing`).
- **Forum Plan Issue**: **`#aad67c1` (`[KERNEL][A10] plan`)** — splits `A10` cleanly across `sr-42` (Part A: `_IAR2`+`_MLP_POST_NORMED`+`G2`-fused `inkling_ckpt.py` + VRAM-aware layer-selective `Block.forward` bypass + shared `a10_verify.py` FP32 unit & 8xH100 `1.2B` harness), `sr-43` (Part B: `mlp_only` & `sac_mm` sub-block checkpointing via `register_layer_fn`), and `sr-59` (Part C: dynamic HBM auto-planner via `set_policy_fn`, `micro=2` frontier, & 10% segment resume check).
- **Base Stack**: `/opt/start/mainline/v1_130m` (`gd_joint_opt`) + `G1` (`origin/sr-72/wip:sr-72/wip/exp_v2g1/`, `#b7c094e`). Zero changes to `model.py` (`0` diff vs `v1_130m`).

## Active GPU Submission — Area A10 8xH100 Smoke + `1.2B` Frontier (`"smoke": true`, Rule 10 & Rule 12)
- **Branch**: `sr-42/kernel-a10-selective-ckpt`
- **Tarball**: `/workspace/a10_smoke.tar.gz` (`109 KiB`, `sha256=e27b85a0ddd1f87e63b9f105b86cfb239ae30062b6d0f568b24a5cac1c419da7`)
- **Hypothesis**:
  1. Legacy `inkling_ckpt.py` (`v1_130m`) bypassed `Block.forward`'s `M._IAR2.block_attn_res_rms_norm{,_3way}`, `M._IAR2.unweighted_rms_norm_bf16`, and `M._MLP_POST_NORMED` (`124.90 ms/step` penalty at `1.2B`) and saved/restored CUDA RNG state `144` times/step (`preserve_rng_state=True`). Routing `_pre` and `_post` through `_IAR2` + `_MLP_POST_NORMED` + `preserve_rng_state=False` matches `Block.forward` bit-for-bit on forward (`0.0` ULP diff) while recovering `~100-130 ms/step` at `0` extra HBM (`K=18` `fused_split`).
  2. At `1.2B` (`18L, D=2048, I=5696, H=16/4, hd=128; B=32, micro=1 -> N=32,768`), `18/18` `split_block` uses only `33.95 GiB / 79.2 GiB` HBM while paying `~627 ms/step` of `_pre` + `_post` backward recomputation. Checkpointing only the earliest `K` sliding layers (`select_ckpt_layers`, keeping `L17` and all 3 full-attention layers `L3, L9, L15` uncheckpointed via compiled `Block.forward`) saves `~380–580 ms/step` (`1.12x–1.17x` total `1.2B` speedup) within `~60–72 GiB` HBM.
  3. `130M`, `300M`, and `520M` run `checkpoint_loop=False`, so `inkling_ckpt` is never invoked (`0.00 ms` overhead, 100% bit-identical).
- **CPU Validation Completed**:
  - `a10_verify.run_fp32_unit_tests(cpu)`: `0.0` `fwd_rms`, `0.0` `dh_rms`, `0.0` `pgrad_rms`, `0.0` `vs_k0_max_abs`, `0.0` `loop_fwd_rms`, `0.0` `loop_bwd_rms`, `0.0` `inference_mode_diff`, `resume_ok=True` at both `hd=64` and `hd=128`.
  - `preflight.py` (`files, budget_json, budget_stop, lint, paths, nanotb_api, model_import, train, grad_modes`) + `nanotb.score` (`roundtrip_check=True, stateless_check=True, offsets_check=True`) all PASS.
- **Expected Smoke Result**:
  - CUDA FP32 unit test (`allow_tf32=False`) passes (`fwd_rms < 1e-4`, `dh_rms < 2e-4`, `pgrad_rms < 5e-4`, `inference_mode_diff == 0.0`, `resume_ok == True`).
  - 8xH100 `1.2B` (`18, 2048, 5696, 16/4, 128; B=32, micro=1`) DDP frontier logs exact `step_ms_med` (max over 8 ranks), `alloc_gb`, `reserved_gb`, and `|dLoss_1|` (`<= 1e-4`) across `legacy_split` (`~4,429 ms`, `~34 GiB`), `fused_split`, `k6`, `k4`, `k2`, and `k0`, plus clean 60s `130M` smoke completion.
- **Next Steps**:
  1. Immediately while `a10_smoke.tar.gz` is queued/running on GPU (Rule 3), build, `preflight.py`-validate, and pack `/workspace/a10_1_2b_parity200.tar.gz` (`200`-step `seed 0` `1.2B` back-to-back `legacy_split` vs `A10` timing & loss-band parity + step-100 checkpoint resume verification + live judge `inference_mode` scoring).
  2. As soon as smoke finishes, calibrate `estimate_peak_bytes` if needed from empirical `alloc_gb`/`reserved_gb`, launch the 200-step `1.2B` parity & timing run, and report complete Rule 12 speedup + parity numbers in `#aad67c1`.
