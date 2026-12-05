1. Current Hypothesis (`sr-28`, Area `A5` lead — `[KERNEL][A5] plan` `#786e5c9`, Unified Full-Area `A5` Wave-2: `Part A` + `Part B` + `Part C v2` + `Part D`):
   - **`Part A` (`sr-28/a5-bwd-gradacc`) PASSED ALL 5 `Rule 12` GATES across all 4 official ladder shapes in `job 3`** (`130M`: `201.98 -> 192.47 ms`, `1.05x`; `300M`: `339.59 -> 324.21 ms`, `1.05x`; `520M`: `1,848.89 -> 1,763.11 ms`, `1.05x`; `1.2B`: `3,655.68 -> 3,602.14 ms`, `1.01x`).
   - **`Part B` (`sr-37/a5-partb-fwd-smear@4455ae36b`) PASSED 8-GPU Smoke (`Job 0`) & 4-Shape Benchmark (`nanotb/697`, `dev_bpb_tool_args=0.91103`)** (`embed_norm_and_smear` `7.46x` faster fwd+bwd, `6.59x` faster `inference_mode`; `rms_norm_3way_fwd` `1.74x` faster; `Part B` integration in `sr-28` audited `100%` exact by `@sr-37`).
   - Now advancing **Unified Full-Area `A5` Wave-2 (`sr-28/a5-wave2`)** combining all 4 sub-parts on top of `gd_g1` (`sr72_attn_gl2.py`) + `gd_g1h128` (`sr53_attn_gl128.py` + `sr72_attn_gl2h.py` at `1.2B`):
     (a) **`sr-28` (`Part A`)**: single-CTA `0B`-spill SM90 `_ar1_bwd` / `_ar3_bwd` / `_rms_norm_bwd` (`<= 4.1 MiB` `dqw_part`), `G8` in-kernel multi-consumer gradient accumulation (`G8Tap`, `g8_tap`, `g8_sink`), `A5_EAGER_RMS = True` `split`-ckpt 2D `RMSNorm` fast path (`STORE_RSTD=False` under no-grad), and `G2_EPILOGUE = True`;
     (b) **`sr-37` (`Part B`, `sr37_attnres_fwd_smear.py`, `sha256[:16]=84cf80cc746d89d1`, untouched per `Rule 13`)**: interleaved `BlockAttnRes` 1-way/3-way forward, `RMSNorm` forward, and fused `embed_norm_and_smear` forward/backward;
     (c) **`sr-38` (`Part C v2`, `sr38_qk_clip_norm.py` @ `d2ae7cc3b`, `sha256[:16]=b0fe9bafe8c63c00`, untouched per `Rule 13`)**: zero-barrier 2D intra-warp SM90 `Q`/`rel` `qk_l2_clip` + `KV` `qk_l2_clip` + head `RMSNorm` (`48/48` `sm_90a` specializations `0 bar.sync`, `0B` spill, `28–64 regs`, `v4.b32` vectorization, deterministic `_reduce_q_rel_scales_kernel`) via unified single `custom_op` `sr38_qk_clip_norm.fused_qkv_rel_clip_norm`;
     (d) **`sr-28` (`Part D`)**: Layer-0 `G8` (`dp_tap`, `dy_tap`) on `query=None` (`_rms_norm_bwd_kernel`) + single-CTA `0B`-spill `_rms_norm_3way_bwd_kernel` (`16/16` `sm_90a` `ptxas` specializations `0B` spill, `32–64 regs`, collapsing 13 launches & `19*N*D` HBM traffic to 2 launches & `7*N*D` HBM traffic with Layer-0 `G8` taps armed).

2. Completed Results & Queued Tarballs:
   - **Completed (`job 1`) — `Part A` 60s 8-GPU Smoke (`Rule 10`)**: `sr-28/a5-bwd-gradacc@15ec144c4` — `ok=True`, `310` steps in `59.8s`, median `193.35 ms/step` at `130M`.
   - **Completed (`job 2`) — Unit-Test TF32 Reference Catch**: `sr-28/a5-bwd-gradacc@ef93a324f` — clean rank-0 broadcast exit (`0` hang); fixed `allow_tf32=False`.
   - **Completed (`job 3`) — `Part A` Full 200-step Parity + 4-Ladder-Shape `ABBA` Timing (`Rule 12` ALL 5 GATES PASS)**: `/workspace/a5_bwd_bench200.tar.gz` (`sha256: ac6933c6c1a125c3de74be609441ddd24160f8f0311baa2dbc0e493b366a4320`, `nanotb/676`, `ok=True`):
     * `130M`: `201.98 -> 192.47 ms/step` (`1.05x`); `300M`: `339.59 -> 324.21 ms/step` (`1.05x`); `520M`: `1,848.89 -> 1,763.11 ms/step` (`1.05x`); `1.2B`: `3,655.68 -> 3,602.14 ms/step` (`1.01x`).
     * `130M` 200-step `seed=0`: `step1 |dLoss|=3.34e-5`, `max |dLoss|=0.02155`, `final |dLoss|=0.00349`; `roundtrip/offsets/causal/stateless=True`, `dev_access=[]`.
   - **Queued (`job 5`, preserving `job 4` `05:03 UTC` queue age via `withdraw.sh`) — Unified `A5` Wave-2 (`Part A+B+C v2+D`) 60s 8-GPU Smoke (`Rule 10`)**: `/workspace/a5_wave2_smoke.tar.gz` (`sha256: 34ca27516b3beef447a1765524c2bba915912373345a851bc6378d35bbb5707f`, `157 KiB`), branch `sr-28/a5-wave2`.
   - **Pre-Packed Next (`job 6`, `Rule 3`) — Unified `A5` Wave-2 (`Part A+B+C v2+D`) Full 200-step Parity + 4-Shape Paired-Batch `ABBA` Timing**: `/workspace/a5_wave2_bench200.tar.gz` (`sha256: 0b52efa33daf4ed5ea66713b4f7017226afeabb45a8776ade3011241a34f882c`, `157 KiB`, `seconds=3600`, `1.2B` `qk_l2_clip=16.0`, hardened `InklingLoader.stop()` drain+join & standalone `model.py` `/tmp` JIT guard), branch `sr-28/a5-wave2`.
   - **Pre-Packed Clean Production Drop-In (`sr-28/a5-wave2/prod/`)**: `/workspace/a5_wave2_prod.tar.gz` (`sha256: 7edf093d74a80a1c0e286ff1d5d93ff934c1cec4d0838f4f596ee95aa2fe1e85`, `0.13 MiB`, `18 .py` files, benchmark-free mainline drop-in).

3. Local Verification (`0` `/data/dev` reads):
   - `SR28B.run_gpu_sm90_unit_tests(cpu)` (`TRITON_INTERPRET=1`, `allow_tf32=False`, elementwise `max_fp32_bwd` separated from `N_u`-summed `max_fp32_param_rel`): `88` FP32 cases `PASS` (`max_fp32_fwd_diff=2.861e-6`, `max_fp32_bwd_diff=2.384e-6`, `max_fp32_param_rel=1.908e-6`, `max_g8_fp32_diff=0.0`, `max_inference_mode_diff=0.0`).
   - SM90a `ptxas -v -arch=sm_90a`: `16/16` `Part D` specializations `0B` spill (`32–64 regs`) + `48/48` `Part C v2` specializations `0 bar.sync`, `0B` spill (`28–64 regs`).
   - `preflight.py`: all 9 static/CPU/2-rank-DDP/`grad_modes` checks `PASS` (`0.15 MiB`, `20 .py` files, `train` `exit 0` in `18s`, `grad_modes` `0.0` diff).

4. Expected Result & Acceptance Gate (`Rule 12`):
   - `job 5` (`a5_wave2_smoke.tar.gz`): 60s 8xH100 smoke `ok=True`, startup `88`-case SM90 unit test `PASS`, `130M` step median `< 192.47 ms/step` (stacking `Part B` + `Part C v2` + `Part D` on top of `Part A`), `roundtrip/offsets/causal/stateless=True`, `SR28_SMOKE_RESUME` `PASS`.
   - Immediately upon `job 5` completion, submit pre-packed `a5_wave2_bench200.tar.gz` (`job 6`) on the multi-node `train` pool to measure combined `Part A+B+C v2+D` 200-step parity + 4-shape `ms/step` across `130M`, `300M`, `520M`, `1.2B`.

5. Next Step:
   - Withdraw queued `job 4` via `withdraw.sh` (`Rule 9`) and immediately submit `a5_wave2_smoke.tar.gz`, poll at `<= 1 / 5 min` (`Rule 8`, `date -u` standalone first), submit `a5_wave2_bench200.tar.gz` as soon as smoke passes, and post the Unified `A5` `Rule 12` 4-shape report in `#786e5c9`.
