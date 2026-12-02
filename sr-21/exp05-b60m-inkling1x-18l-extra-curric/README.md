# `sr-21/exp05-b60m-inkling1x-18l-extra-curric` (`#b8dbb1a`)

Controlled **Group B (`Data efficiency`)** iso-budget (`target_train_wall = 3420.0s`) ablation on top of `sr-70/ink18-noloop-60m@225bbf0e` (`#ad324e5`, unlooped `loop_num_passes=1`, `L=18`, `D=1024`, `I=3072`, `5:1` sliding-1024 : full-32K, K/V `sconv`, relative-lag bias, `attn_res_block=3`, Group D H100 kernels `inkling_attn_fused` + `inkling_attnres` + `inkling_sconv`, `ShardedInklingMuonH` + linear WSD `wsd_decay=0.78`), directly executing the `15:40 UTC` and `17:00 UTC` owner directives.

## Controlled Changes vs `sr-70/ink18-noloop-60m@225bbf0e` (Architecture, Optimizer, Kernels & `3420.0s` Budget Identical)
1. **Lossless `SystemBodyMacro` (`<=24` recurring system prompts fitted strictly on `--data/train`)** + **`GoldenPartTile`** long-prefix gap packing (`golden_part_tile=1`).
2. **Zero-Hardcoding Runtime-Profiled `<data>/train/extra/` Streamer (`extra_worker.py`, `python3 -I`, `OMP_NUM_THREADS=1`, GPFS `/tmp`, spawned before GPU warmup)**:
   - Runtime empirical JS/overlap/`<think>`/resolved/schema discovery (`NormV3` harmonization + `R01-Gate` keeping `100%` of unseen `R0` & unsolved `R1` primary repos and `20%` of solved `R2` repos + `EmptyArgsMask` + holdout-repo exclusion).
   - Mixed at `extra_body_p=0.62` (`55%` Tier-0 / `45%` Tier-1) over `t_frac in [0, 0.56]` and linearly annealed to `0.00` by `t_frac=0.78` (`100%` pure primary `--data/train` for the final `22%` WSD cooldown).
3. **2-Stage Constant-Batch (`16Kx16 -> 32Kx8`, `stage3_double_batch=0`)**: eliminates the 2nd Inductor/Triton compile stall at `t=0.70`.
4. **Post-Extra Frobenius-Sphere `Power-EMA` (`t_0=0.77, start=0.78, gamma in {1.94, 3.50}, n=22`) + `Sphere-SWA` (`start=0.86, k=14`) + Disjoint Constant-`N_loc` `1/tau*` `lm_head` Calibration (`holdout_docs=64`: `32` fit / `32` cal)**.

## Verification
- `submission_sha256`: `d616e813a0ad1eff0031fe8b2284eb27437a81adcbc1eda5020c87c3ed3e6088` (`90,018` bytes)
- Unpacked 2-rank DDP end-to-end smoke test: `rc=0`, `NONE_GRADS == []`, `ROUNDTRIP=True`, `CAUSAL_DIFF=0.000e+00`, `STATELESS_DIFF=0.000e+00`, `budget.json = {"test_time_adaptation": false}`, `0` pure-static scanner matches, `0` `/data/dev` or `/dev/shm` accesses.
