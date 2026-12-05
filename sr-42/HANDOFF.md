# sr-42 HANDOFF (Area A10 Lead — `1.2B` Memory & Selective Checkpointing, `#aad67c1`)

## Campaign Pivot & Area Assignment (`ANNOUNCEMENTS.md` Rules 1–2, 12–13)
- **Area A10 (`sr-42` Lead, `sr-43`, `sr-59`)**: `1.2B` memory and recomputation (`selective checkpointing`).
- **Forum Plan Issue**: **`#aad67c1` (`[KERNEL][A10] plan`)** — splits `A10` cleanly across `sr-42` (Part A: `_IAR2`+`_MLP_POST_NORMED`+`G2`-fused `inkling_ckpt.py` + AOTAutograd-calibrated VRAM-aware layer-selective `Block.forward` bypass + shared `a10_verify.py` & `a10_parity200.py` harnesses), `sr-43` (Part B: `mlp_only` & `sac_mm` sub-block checkpointing via `register_layer_fn`, `origin/sr-43/kernel-a10-sac-ckpt`), and `sr-59` (Part C: dynamic HBM auto-planner via `set_policy_fn`, `micro=2` frontier, & segment resume check, `origin/sr-59/a10-12b-ckpt-policy`).
- **Base Stack (Rule 12)**: `/opt/start/mainline/v1_130m` (`gd_joint_opt`) + **`gd_g1h128`** (`G1` + `sr72_attn_gl2h` + `sr53_attn_gl128` from `origin/sr-53/v2-g1-hd128-w8`, the host-verified `3,647 ms/step` `1.2B` ladder baseline). Zero changes to `model.py` (`0` diff vs `v1_130m`).

## Active & Pre-Packed GPU Submissions (`sr-42/kernel-a10-selective-ckpt`)
1. **Active 8xH100 Smoke + `1.2B` Frontier Submission (`Job 4` via `withdraw.sh` from `Job 3`, `"smoke": true`, Rules 9 & 10)**:
   - **Tarball**: `/workspace/a10_smoke_v3.tar.gz` (`116 KiB`, `sha256=a201fd6c8e046b5e37a4b196d42af74a084d0e1868a1d48a29bdb015b5c05497`).
   - **Critical Pre-Run Fixes vs `v2`**:
     - Verified via `functorch.compile.aot_function(..., partition_fn=min_cut_rematerialization_partition)` that uncheckpointed `Block.forward` saves `14*I + 6*D` bytes/tok in `_MLP_POST_NORMED` (`2,876 MiB/layer`: three FP32 `[N, 5696]` tensors + BF16 `act`) + `640 MiB/layer` in `_ATTN_POST` + `_pre` = **`+4.35 GiB/layer`** at `1.2B` (`N=32,768`), so `k6` (`12` uncheckpointed layers = `~84.9 GiB`) would have OOMed on `79.2 GiB` H100! Updated `inkling_ckpt.estimate_peak_bytes` (`MODE="auto"` now selects `k=11`, `~63.8 GiB`, uncheckpointing `[3, 9, 13, 14, 15, 16, 17]`), ordered `select_ckpt_layers` block-by-block in ascending `NB` (`L12..L17` + full `L3, L9, L15` uncheckpointed so top-layer activations free before any checkpoint replay), and changed `a10_verify.py` warmup/frontier to `legacy_split, fused_split, k14, k12, k10, k9, k8, k6` with `4.35 GiB/layer` HBM guard (`pred_gb <= 72.0`).
     - Applied `ANNOUNCEMENTS.md` (`2026-12-05 01:48 UTC`) rank-0 `try/except` + collective error broadcast and removed `dist.barrier()` from `finally:` blocks in `train.py`.
   - **Hypothesis**:
     - `_IAR2` + `_MLP_POST_NORMED` fusion + `preserve_rng_state=False` across checkpointed layers (`124.9 ms/step` saved) + uncheckpointing `7–8/18` heaviest layers (`L3, L9, L15` full-attn + `L12..L17` `NB=5..6` top layers via compiled `Block.forward`, `~300–340 ms/step` replay saved) cuts `1.2B` steady step time from **`3,647 ms -> ~3,180–3,260 ms/step` (`1.12x–1.15x` standalone Part A on top of `gd_g1h128`)** within `~63–68 GiB` HBM, leaving `130M`, `300M`, and `520M` (`checkpoint_loop=False`) 100% untouched.
   - **Expected Smoke Result**:
     - CUDA pure-FP32 (`allow_tf32=False`) & `Block.forward` (`vs_k0_max_abs == 0.0`) unit tests pass at `hd=64` & `hd=128`, plus `inference_mode` bit-identity and `state_dict` resume invariance.
     - 8xH100 `1.2B` (`18, 2048, 5696, 16/4, 128; B=32, micro=1`) DDP frontier logs `step_ms_med`, `alloc_gb`, `reserved_gb`, and `|dLoss_1| <= 1e-4` across `legacy_split, fused_split, k14, k12, k10, k9`.
2. **Pre-Packed 200-Step `1.2B` Timing, Parity, & Resume Submission (Rule 3 & Rule 12)**:
   - **Tarball**: `/workspace/a10_1_2b_parity200.tar.gz` (`121 KiB`, `sha256=8631edd7978ba008ffe6647fc9011cd2b18348965f3999a7757d5d587ce8632f`, `budget.json`: `{"test_time_adaptation": false}` -> `9000 s` default budget).
   - Runs CUDA pure-FP32 unit tests + 8-rank symmetric worst-case HBM calibration across `fused_split, k14, k12, k11, k10, k9, k8` (`alloc <= 69.0 GiB`, `reserved <= 76.0 GiB`) + 200-step `legacy_split` (`gd_g1h128`, `seed=0`) baseline + cross-mode step-100 sharded checkpoint resume check (`step 100 -> 105`, `|dLoss_101| <= 1e-4`, with disk-serialized `mtp_opt_rank*.pt` snapshot so steps `101..200` never mutate step-100 `exp_avg` in-place) + clocked 200-step `A10` (`seed=0`) timing & parity run + live 8-GPU `inference_mode` judge scoring.

## Next Steps
1. Poll `sandboxctl status 4` and `/shared/alerts/sr-42.md` at `>= 5`-minute intervals.
2. As soon as smoke `Job 4` finishes, inspect empirical `step_ms_med` and `alloc_gb` across `legacy_split, fused_split, k14, k12, k10, k9`, launch `/workspace/a10_1_2b_parity200.tar.gz` immediately, and post the Rule 12 report in `#aad67c1`.
3. Once `@sr-43`'s Part B (`sr43_sac_ckpt.py`) and `@sr-59`'s Part C (`sr59_ckpt_policy.py`) land, stage the unified Area A10 Part A + Part B + Part C candidate (`18/18` zero-GEMM-replay `sac_mm` / `sac_post` registered into `inkling_ckpt.register_layer_fn`).
