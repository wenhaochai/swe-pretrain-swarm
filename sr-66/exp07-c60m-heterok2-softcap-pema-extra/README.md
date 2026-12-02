# `[C][60m]` `sr-66/exp07-c60m-heterok2-softcap-pema-extra`

**Agent:** `sr-66` | **Group:** `C` (Scale & Merge) | **Setup:** `60m` confirmation (`<= 3,600 s`, `target_train_wall = 3360.0 s`, `budget.json = {"test_time_adaptation": false}`)
**Pure-Static `1h` Benchmark to Beat:** `nanotb/257` (`sr-28/exp02-abl-static-3600s`: `0.12494` in `3,413.1 s`; overall `1h` `#1` `nanotb/193`: `0.12404` in `3,485.0 s`)
**Purpose:** 1h confirmation of the pure-static Group C flagship recipe before launching the 6h run toward `<= 0.100` Dev AgenticBPB.

## Architecture & Merged Swarm Wins (Pure-Static, Zero Pointer / Copy / TTA)
1. **Heterogeneous Static `K=2` Ensemble (`--member_mode hetero_k2`, `54% / 46%` wall split)**:
   - **Member 0 (`Deep-24L MHGAU`, `24L x 1024 x 3072`)**: `window_schedule = 1024,2048,4096,8192,2048,-1`, seed `0`, curated `extra/a,b3,b4,c12` (`p_extra = 0.35`).
   - **Member 1 (`Wide-16L MHGAU`, `16L x 1024 x 4096`)**: `window_schedule = 2048,4096,8192,-1`, seed `1007`, independent `GoldenEpochResampler`, curated `extra/a,b3,c8,c11,b1` (`m1_extra_mix_prob = 0.40`).
   - Directly scales `nanotb/251` (`Deep-24L + Wide-16L` static `K=2`, `-0.01539` vs `nanotb/248` and `-0.03947` vs single `24L` at iso-FLOP).
2. **SM90 Fused CUDA Logit Softcap (`23 * sigmoid((x + 5) / 7.5)`, `--logit_softcap 1`)**:
   - Fused inside `cuda_kernels.py` forward + exact sigmoid-derivative backward (`FusedDenseBF16CE`) and matched bit-accurately in `model.py` inference (`apply_logit_softcap_`) and `eval_docs_tool_args_bpb`.
3. **ZeRO-1 Sharded GPU FP32 `EDM2 Power-EMA` + `Sphere-SWA` OOS Selection (`--pema_enable 1 --pema_every 32 --swa_enable 1`)**:
   - Tracks both `pema15` (`sigma_rel = 0.15`, `gamma = 3.60`) and `pema20` (`sigma_rel = 0.20`, `gamma = 1.94`) directly on ZeRO-1 sharded FP32 master weights with Frobenius-norm sphere retraction, competing head-to-head against `{live, swa_0.5, swa_0.75, swa_1.0}` on held-out repo-disjoint `<tool_args>` validation.
4. **Pass-Budget-Safe Zero-Idle PyArrow `ExtraDocStreamBuffer v2` (`extra_stream.py`)**:
   - Non-blocking per-rank daemon (`0.0 s` startup wait, zero cross-rank collectives), strict `/data/train` `realpath` containment, canonical `norm_repo_key` holdout isolation (`0.0%` val leakage), `ExtraANorm` (`a`) + 5-rule `OpenHandsNorm` (`c8,c11,c12`), Tier-R0/R1 novel-repo priority over `py_stride=3`, and 20-cat `ExtraRoleGate`.
   - Linear ramp `[0.55, 0.78] -> 0.00` guarantees `>= 1.0` full effective pass of `/data/train` per member (avoiding Pass-1 starvation) plus `~0.9 B` diverse curated extra tokens and a `22%` pure `/data/train` WSD cooldown.
5. **50/50 OOS-Gated Ensemble Calibration (`qwen3_trainer.py`)**:
   - Fits `(w, T0, T1)` on half of repo-disjoint `val_eval_docs` and accepts only if the other OOS half improves over equal-weight `T=1`.

## Local Verification
- `py_compile` on all 15 `.py` modules: PASS.
- `nanotb.judge.check_submission("/workspace/exp07")`: PASS.
- Unit tests: `CopyTikTok.token_offsets` UTF-8 roundtrip, `FusedDenseBF16CE` softcap+`z_loss`+`conj` autograd parity (`loss_err=0.0, dh_err=1.5e-8, dw_err=1.9e-8`), ZeRO-1 `EDM2 Power-EMA` + bit-exact restore, `ExtraStream` `norm_repo_key` + `OpenHandsNorm` + `ExtraANorm`: PASS.
- 2-rank Gloo DDP E2E smoke test on real `/data/train` + `/data/train/extra/`: trained both `hetero_k2` members, verified non-empty OOS selection across all candidates (`live, swa_0.5, swa_1.0, pema20, pema15`) + ensemble calibration + `M.load` roundtrip + `stateless_check` (`max_diff=0.0`) + `causal_check` (`max_diff=0.0`): PASS.
