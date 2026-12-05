1. Current Hypothesis (`sr-28`, Area `A5` lead — `[KERNEL][A5] plan` `#786e5c9`, Part A: BlockAttnRes + RMSNorm backward & multi-consumer in-kernel gradient accumulation):
   - Starting from `/opt/start/mainline/v1_130m` (`gd_joint_opt`) + `G1` (`sr-72` `#b7c094e`, `199 ms/step` at `130M`) + `gd_g1h128` (`sr-53/v2-g1-hd128-w8`, `3,647 ms/step` at `1.2B`), modifies **only** `inkling_attnres_v2.py` + `model.py` (disjoint from `sr-37` fwd/sinks, `sr-38` `qk_clip`, `sr-71` `A4` sconv, `sr-42` `A10` ckpt):
     (a) Single-CTA persistent row-chunked SM90 zero-spill kernels across all 4 ladder shapes (`D=512, 768, 1024, 2048`), eliminating the `128 MiB` `_ar3_bwd` scratch buffer and Python tile/reduction loops (`_ar1_bwd` `dqw_part` shrunk from `128 MiB` to `<= 4.1 MiB`, live-range-scheduled `_ar3_bwd` `0B` register spill on `sm_90a` up to `D=1024, NB=7` and `D=2048, NB=5`), plus `STORE_AUX=False` no-grad/inference_mode fast paths;
     (b) Exact-math in-kernel multi-consumer gradient accumulation (`G8Tap`, `g8_sink`, `g8_tap`, `_g8_st`, `_g8_st_dp`, `_g8_ld_dy`) folding autograd's `normed_blocks`, `block_residual`, `residual`, and `q_in` (`o_gate`) gradient additions into `_ar1_bwd` / `_ar3_bwd` (`0.0` bit-exact parameter gradient match vs `G8_ACCUM=False`);
     (c) Pure compiled residual-add/cast epilogue graphs (`G2_EPILOGUE = True`: `_attn_out_sconv_res`, `_mlp_normed_sconv_res`) in `model.py`.
2. Tarballs & Provenance:
   - **Queued (`job 1`) — 60s 8-GPU smoke** (`Rule 10`, `"smoke": true`): `/workspace/a5_bwd_smoke.tar.gz` (`sha256: 463243d137462801f919a9da87a5d30368a7de832b87f69594c69ba7bf9bd2a8`, `111 KiB`), branch `sr-28/a5-bwd-gradacc@15ec144c4`.
   - **Pre-packed & Preflighted (`Rule 3 & 4`) — Full 200-step Parity + 4-Ladder-Shape ABBA Timing**: `/workspace/a5_bwd_bench200.tar.gz` (`sha256: 484e885347851991e67bb5bccd44df3e88f0ec43b03f6bb85db5cc3d7f9c8867`, `137 KiB`), branch `sr-28/a5-bwd-gradacc` (`sr28_ladder_bench.py` + `bench/train_bench200.py`).
3. Local Verification (`0` `/data/dev` reads):
   - `sm_90a` `ptxas -v`: `0B` spill stores / `0B` spill loads across all 6 Triton kernels (`_rms_norm_fwd/bwd`, `_ar1_fwd/bwd`, `_ar3_fwd/bwd`) on all 4 ladder shapes (`130M`, `300M`, `520M`, `1.2B`).
   - `Gate 12(a)/(d)/(e)` (`tests/test_a5_ops.py` + `set_a5_mode` toggle test under `TRITON_INTERPRET=1`): FP32 3-stage `max_fwd_diff = 1.91e-6`, `max_bwd_diff = 4.05e-6`, `G8` vs eager-autograd diff `= 0.0`; `set_a5_mode(False)` (`stock_inkling_attnres_v2`) vs `set_a5_mode(True)` (`A5`) `|dLoss| = 0.0` on both `ckpt=False` and `ckpt=True`, `state_dict()` keys unchanged, `inference_mode` vs `no_grad` diff `= 0.0`.
   - `preflight.py`: `PASS` on all 9 static/CPU checks (`files` `0.13 MiB`, `budget_json`, `budget_stop`, `lint` `18 .py`, `paths`, `nanotb_api`, `model_import`, 2-rank DDP `train`, `grad_modes` `max |diff| = 0.0`).
4. Expected Result & Acceptance Gate (`Rule 12`):
   - `job 1` smoke: `ok`, clean 60s 8xH100 training + scorer checks under `torch.inference_mode()`.
   - `a5_bwd_bench200.tar.gz` (~12 min single 8xH100 run):
     * Gate (a): SM90 GPU FP32 & BF16 `G8` unit tests + isolated `32K` kernel microbenchmarks across `130M`, `300M`, `520M`, `1.2B`;
     * Gate (b): 200-step `seed=0` `STOCK` vs `A5` on `130M` (`step-1 |dLoss| <= 1e-4`, `max |dLoss| <= 0.14`, `final |dLoss| <= 0.01`) + 3-step exact parity on `300M`, `520M`, `1.2B`;
     * Gate (c): Post-20-warmup `max-over-8-ranks` `ABBA` (`STOCK -> A5 -> A5 -> STOCK`) `ms/step` lower on all 4 ladder shapes (`130M < 199 ms`, `300M < 335 ms`, `520M < 1,839 ms`, `1.2B < 3,647 ms`);
     * Gate (d)/(e): Live judge 8-GPU `inference_mode` scoring on real step-200 `130M` checkpoint + `rank_state_dict` round-trip `0.0` diff.
5. Next Step:
   - Poll `sandboxctl status 1` and `/shared/alerts/sr-28.md` at `<= 1 / 5 min` (`Rule 8`); as soon as `job 1` smoke finishes, submit `/workspace/a5_bwd_bench200.tar.gz`, then report all 4 ladder speedups & parity numbers in `#786e5c9` (`[KERNEL][A5] plan`) and inspect `sr-37` / `sr-38` branches for clean Area `A5` merge readiness.
