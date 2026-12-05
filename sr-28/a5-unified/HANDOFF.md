1. Current Hypothesis (`sr-28`, Area `A5` lead — `[KERNEL][A5] plan` `#786e5c9`, Unified Full-Area `A5`: `Part A` + `Part B` + `Part C`):
   - **`Part A` (`sr-28/a5-bwd-gradacc`) PASSED ALL 5 `Rule 12` GATES across all 4 official ladder shapes in `job 3`** (`130M`: `201.98 -> 192.47 ms`, `1.05x`; `300M`: `339.59 -> 324.21 ms`, `1.05x`; `520M`: `1,848.89 -> 1,763.11 ms`, `1.05x`; `1.2B`: `3,655.68 -> 3,602.14 ms`, `1.01x`).
   - Now advancing **Unified Full-Area `A5` (`sr-28/a5-unified`)** combining:
     (a) **`sr-28` (`Part A`)**: single-CTA `0B`-spill SM90 `_ar1_bwd` / `_ar3_bwd` / `_rms_norm_bwd` (`<= 4.1 MiB` `dqw_part`, zero `128 MiB` scratch), `G8` in-kernel multi-consumer gradient accumulation (`G8Tap`, `g8_tap`, `g8_sink`), `A5_EAGER_RMS = True` `split`-ckpt 2D `RMSNorm` fast path (`STORE_RSTD=False` under no-grad), and `G2_EPILOGUE = True`;
     (b) **`sr-37` (`Part B`, `sr37_attnres_fwd_smear.py`, `sha256[:16]=84cf80cc746d89d1`, untouched per `Rule 13`)**: interleaved `BlockAttnRes` 1-way/3-way forward, `RMSNorm` forward, and fused `embed_norm_and_smear` forward/backward;
     (c) **`sr-38` (`Part C`, `sr38_qk_clip_norm.py`, `sha256[:16]=507b0aad7b28ebb0`, untouched per `Rule 13`)**: fused `Q`/`rel` `qk_l2_clip` + `KV` `qk_l2_clip` + head `RMSNorm` forward/backward (`@torch.library.custom_op`), on top of `gd_g1` (`sr72_attn_gl2.py`) + `gd_g1h128` (`sr53_attn_gl128.py` + `sr72_attn_gl2h.py` at `1.2B`).

2. Completed Results & Queued Tarballs:
   - **Completed (`job 1`) — `Part A` 60s 8-GPU Smoke (`Rule 10`)**: `/workspace/a5_bwd_smoke.tar.gz` (`sha256: 463243d137462801f919a9da87a5d30368a7de832b87f69594c69ba7bf9bd2a8`), `sr-28/a5-bwd-gradacc@15ec144c4` — `ok=True`, `310` steps in `59.8s`, median `193.35 ms/step` at `130M`, `roundtrip/offsets/causal/stateless=True`.
   - **Completed (`job 2`) — Unit-Test TF32 Reference Catch**: `sr-28/a5-bwd-gradacc@ef93a324f` — clean rank-0 broadcast exit (`0` hang); fixed `allow_tf32=False` in `run_gpu_sm90_unit_tests`.
   - **Completed (`job 3`) — `Part A` Full 200-step Parity + 4-Ladder-Shape `ABBA` Timing (`Rule 12` ALL 5 GATES PASS)**: `/workspace/a5_bwd_bench200.tar.gz` (`sha256: ac6933c6c1a125c3de74be609441ddd24160f8f0311baa2dbc0e493b366a4320`, `nanotb/676`, `ok=True`):
     * **Gate (a) SM90 Unit + 32K Microbench**: `72` FP32 cases `PASS` (`max_fp32_fwd=2.861e-6`, `max_fp32_bwd=3.529e-5`, `max_g8_fp32=4.411e-6`, `max_inf_diff=0.0`); isolated 32K kernel microbench: `130M` `4.302 -> 3.236 ms` (`1.329x`), `300M` `6.104 -> 5.209 ms` (`1.172x`), `520M` `12.466 -> 7.967 ms` (`1.565x`), `1.2B` `16.397 -> 9.539 ms` (`1.719x`).
     * **Gate (b) Parity**: `130M` 200-step `seed=0`: `step1 |dLoss| = 3.338e-5 <= 1e-4`, `max |dLoss| = 0.021551 <= 0.14` (step 131), `final |dLoss| = 0.003489 <= 0.01` (`ref=2.498446`, `cand=2.501935`); step-1 `|dLoss|` across all 4 shapes: `130M` `3.34e-5`, `300M` `4.67e-5`, `520M` `6.68e-6`, `1.2B` `1.34e-5`.
     * **Gate (c) Post-20-Warmup `max-over-8-ranks` `ABBA` Median `ms/step`**:
       - `130M`: `201.98 -> 192.47 ms/step` (`-9.51 ms`, **`1.05x`**, `18.43 GiB`); 200-step run: `202.00 -> 193.20 ms` (`-8.80 ms`, `1.05x`).
       - `300M`: `339.59 -> 324.21 ms/step` (`-15.38 ms`, **`1.05x`**, `36.82 GiB`).
       - `520M`: `1,848.89 -> 1,763.11 ms/step` (`-85.78 ms`, **`1.05x`**, `49.45 GiB`).
       - `1.2B` (`gd_g1h128` + `split` ckpt): `3,655.68 -> 3,602.14 ms/step` (`-53.54 ms`, **`1.01x`**, `33.67 GiB`).
     * **Gate (d)/(e) Live Judge Scoring & Resume**: `ok=True`, `roundtrip=True`, `offsets=True`, `causal=True` (`0.0`), `stateless=True` (`0.0`), `dev_access=[]`, `score_seconds=30.38s`; `rank_state_dict` round-trip `keys_unchanged=True, max_abs_diff=0.0`.
   - **Queued (`job 4`) — Unified `A5` (`Part A+B+C`) 60s 8-GPU Smoke (`Rule 10`)**: `/workspace/a5_merged_smoke.tar.gz` (`sha256: 020442a715aacc3231c74f7f381af6dc529716158ffe7989972329c3f0b5993b`, `158 KiB`), branch `sr-28/a5-unified`.
   - **Pre-Packed Next (`job 5`, `Rule 3`) — Unified `A5` (`Part A+B+C`) Full 200-step Parity + 4-Shape Paired-Batch `ABBA` Timing**: `/workspace/a5_merged_bench200.tar.gz` (`sha256: 2afd5936c173dcae08f32a4c1e9e470bfbc43d4fb1864d59ff84960c61f717da`, `158 KiB`, `1.2B` `qk_l2_clip=16.0`, judge NVMe store + `/tmp` JIT, CPU-cloned `rank_state_dict` broadcast), branch `sr-28/a5-unified`.

3. Local Verification (`0` `/data/dev` reads):
   - `SR28B.run_gpu_sm90_unit_tests(cpu)` (`TRITON_INTERPRET=1`, `allow_tf32=False`): `92` FP32 cases `PASS` (`max_fp32_fwd_diff=3.815e-6`, `max_fp32_bwd_diff=2.670e-5`, `max_g8_fp32_diff=0.0`, `max_inference_mode_diff=0.0`).
   - Hardened `train.py` against `nanotb.judge` `noexec` `TMPDIR` / `TORCHINDUCTOR_CACHE_DIR` `header_CxxBuild` `EPERM` (`TMPDIR=/tmp/...`, `cpp_cache_precompile_headers=False`, `torch._dynamo.reset()` between ladder shapes), paired pinned-CPU batch replay across `ABBA` legs, CPU `load_state_dict(init_sd)`, and collective-free `finally:`.
   - `preflight.py`: all 9 static/CPU/2-rank-DDP/`grad_modes` checks `PASS` (`0.15 MiB`, `20 .py` files, `train` `exit 0` in `13s`, `grad_modes` `0.0` diff).

4. Expected Result & Acceptance Gate (`Rule 12`):
   - `job 4` (`a5_merged_smoke.tar.gz`): 60s 8xH100 smoke `ok=True`, startup `92`-case SM90 unit test `PASS`, `130M` step median `< 192.47 ms/step` (stacking `Part B` + `Part C` on top of `Part A`), `roundtrip/offsets/causal/stateless=True`, `SR28_SMOKE_RESUME` `PASS`.
   - Immediately upon `job 4` completion, submit pre-packed `a5_merged_bench200.tar.gz` (`job 5`) to measure combined `Part A+B+C` 200-step parity + 4-shape `ms/step` across `130M`, `300M`, `520M`, `1.2B`.

5. Next Step:
   - Poll `job 4` at `<= 1 / 5 min` (`Rule 8`, `date -u` standalone first), submit `a5_merged_bench200.tar.gz` (`job 5`) the instant `job 4` finishes, and post the Unified `A5` (`Part A+B+C`) `Rule 12` 4-shape report in `#786e5c9`.
