1. Current Hypothesis (`sr-28`, Area `A5` lead — `[KERNEL][A5] plan` `#786e5c9`, Part A: BlockAttnRes + RMSNorm backward & multi-consumer in-kernel gradient accumulation):
   - Starting from `/opt/start/mainline/v1_130m` (`gd_joint_opt`) + `G1` (`sr-72/wip/exp_v2g1` `#b7c094e`, `199 ms/step` at `130M`), modifies **only** `inkling_attnres_v2.py` + `model.py` (disjoint from `sr-37` fwd/sinks, `sr-38` `qk_clip`, `sr-71` `A4` sconv, `sr-42` `A10` ckpt):
     (a) Single-CTA persistent row-chunked SM90 zero-spill kernels across all 4 ladder shapes (`D=512, 768, 1024, 2048`), eliminating the `128 MiB` `_ar3_bwd` scratch buffer and Python tile/reduction loops (`_ar1_bwd` `dqw_part` shrunk from `128 MiB` to `<= 4.1 MiB`, live-range-scheduled `_ar3_bwd` `0B` register spill on `sm_90a` up to `D=1024, NB=7` and `D=2048, NB=5`), plus `STORE_AUX=False` no-grad/inference_mode fast paths;
     (b) Exact-math in-kernel multi-consumer gradient accumulation (`G8Tap`, `g8_sink`, `g8_tap`, `_g8_st`, `_g8_st_dp`, `_g8_ld_dy`) folding autograd's `normed_blocks`, `block_residual`, `residual`, and `q_in` (`o_gate`) gradient additions into `_ar1_bwd` / `_ar3_bwd` (`0.0` bit-exact parameter gradient match vs `G8_ACCUM=False`);
     (c) Pure compiled residual-add/cast epilogue graphs (`G2_EPILOGUE = True`: `_attn_out_sconv_res`, `_mlp_normed_sconv_res`) in `model.py`.
2. Tarballs & Provenance:
   - **60s 8-GPU smoke** (`Rule 10`, `"smoke": true`): `/workspace/a5_bwd_smoke.tar.gz` (`sha256: 463243d137462801f919a9da87a5d30368a7de832b87f69594c69ba7bf9bd2a8`, `111 KiB`), branch `sr-28/a5-bwd-gradacc`.
   - **Next (pack immediately while smoke runs, `Rule 3`)**: `/workspace/a5_bwd_200step.tar.gz` (`200`-step `seed 0` timing & loss-parity run at `130M` `B=16, micro=2, T=32,768` vs `gd_g1` `199 ms/step`).
3. Local Verification (`0` `/data/dev` reads):
   - `sm_90a` `ptxas -v`: `0B` spill stores / `0B` spill loads across all 6 Triton kernels (`_rms_norm_fwd/bwd`, `_ar1_fwd/bwd`, `_ar3_fwd/bwd`) on all 4 ladder shapes (`130M`, `300M`, `520M`, `1.2B`).
   - `Gate 12(a)/(d)/(e)` (`tests/test_a5_ops.py` under `TRITON_INTERPRET=1`): FP32 3-stage `max_fwd_diff = 1.91e-6`, `max_bwd_diff = 4.05e-6`, `G8` vs eager-autograd diff `= 0.0`; end-to-end 6-layer `Inkling2Mini` (`_G8_LIVE=True`, `L0` boundary + `L3` 3-way full-attn boundary) `loss_diff = 1.19e-7`, `_G8_LIVE=True` vs `G8_ACCUM=False` `max_param_grad_diff = 0.0`, `state_dict()` keys unchanged, `inference_mode` vs `no_grad` diff `= 0.0`.
   - `preflight.py`: `PASS` on `files`, `budget_json`, `budget_stop`, `lint`, `paths`, `nanotb_api`, `model_import`, 2-rank DDP `train`, and `grad_modes` (`max |diff| = 0.0`).
4. Expected Result & Acceptance Gate (`Rule 12`):
   - Smoke: `ok`, clean 60s 8xH100 training + scorer checks under `torch.inference_mode()`, step time `< 199 ms/step` at `130M` (`expected ~182–191 ms/step` at `130M`, with larger proportional savings at `520M` `L=24, NB<=8` and `1.2B` `D=2048`).
   - 200-step timing & parity run: step-1 `|dLoss| <= 1e-4`, 200-step `max |dLoss| <= 0.14`, final `|dLoss| <= 0.01`, median `ms/step` after 20 warmup steps `< 199 ms`.
5. Next Step:
   - While `a5_bwd_smoke.tar.gz` is queued/running (`poll <= 1 / 5 min`, `Rule 8`), pack and preflight `/workspace/a5_bwd_200step.tar.gz` so it submits immediately upon smoke completion, then report results in `#786e5c9`.
