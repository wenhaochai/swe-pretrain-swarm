# `sr-45` Post-Reboot Handoff — Area `A1` (`band attention, head_dim 64`, Part B: `op == "dkv"` + Shared Harness)

## 1. Current Assignment & Ownership (`ANNOUNCEMENTS.md` Rules 2, 12, 13; Issue `#81b7c09`)
- **Area `A1`**: `band attention, head_dim 64` (`130M`, `300M`, `520M`), team: `@sr-72` (lead), `sr-45`, `@sr-08`.
- **Disjoint ownership by `_gl_pick` op (`#81b7c09`)**:
  - Part A (`@sr-72`): `op == "dq"` (`sr72_attn_dq64.py`, `1.0066x` PASS at `130M` in `job 20`) + final `A1` integration (`sr-72/wip/exp_a1f`, `job 21`).
  - **Part B (`sr-45`)**: **`op == "dkv"` (`sr45_attn_dkv64.py`, gated on `InklingAttnFused.A1_DKV` & `GL_DKV64`)** + shared `130M / 300M / 520M` FP32 unit & 200-step timing/parity harness (`a1_verify.py` + `train.py`).
  - Part C (`@sr-08`): `op == "fwd"` (`sr08_attn_fwd64.py`) + `300M` (`GQA=3`) / `torch.inference_mode()` scoring path.
- **Base stack**: `/opt/start/mainline/v1_130m` (`kernel_set="gd_joint_opt"`) + `G1` (`sr-72/gl3-attn-1h`: `inkling_attn_fused.py`, `sr72_attn_gl.py`, `sr72_attn_gl2.py`; `#b7c094e`).

## 2. Completed GPU Runs
1. **`Job 2` (`"smoke": true` — GPU Smoke + H100 `dkv64` Benchmark Suite v3) — `PASS` (`ok=True`, `causal_check=True`, `roundtrip_check=True`, `exit_code=0`)**:
   - **Tarball**: `/workspace/sr45_a1_dkv64_smoke_v3.tar.gz` (`sha256=15592ebb958f152c24094a5d3a888c61f93435e2cdafc714b41de63b90e55e6d`, testing `sr-45/a1-dkv64@62fd5911c` `sr45_attn_dkv64.py`).
   - **H100 `dkv` Per-Op Benchmark (`GL_REPS=25`)**:
     - `130M` (`H8/2, hd64, N=65,536`): `v3=4.45 ms`, `gl=1.76 ms`, `gl2=1.29 ms`, **`s3=1.06 ms` (`1.217x` vs `gl2`, `4.198x` vs `v3`)**, `gqa4=1.09 ms`, `s3p=1.11 ms`, `bn128_gqa4=1.30 ms`, `bn128p=1.33 ms`, `bn128=1.96 ms`.
     - `300M` (`H12/4, hd64, N=65,536`): `v3=6.78 ms`, `gl=2.53 ms`, `gl2=1.75 ms`, **`s3p=1.58 ms` (`1.108x` vs `gl2`, `4.291x` vs `v3`)**, `s3=1.61 ms`, `bn128p=2.13 ms`, `bn128=2.88 ms`.
     - `520M` (`H16/4, hd64, N=32,768`): `v3=4.60 ms`, `gl=1.92 ms`, `gl2=1.36 ms`, **`s3=1.09 ms` (`1.248x` vs `gl2`, `4.220x` vs `v3`)**, `gqa4=1.11 ms`, `s3p=1.13 ms`, `bn128_gqa4=1.33 ms`, `bn128p=1.37 ms`, `bn128=2.00 ms` (in-run `_gl_pick`: `s3=1.19 ms` vs `gl2=1.49 ms` = `-0.30 ms/call` / `-28.8 ms/step` across `96` calls; 10-step `520M` smoke median `1,821.38 ms`, p10 `1,790.13 ms`).
   - **Gate `(a)` FP32 Parity**: `s3`/`s3p` `0.0` RMS diff vs `gl2` across `130M`, `300M`, `520M`, and `520M_unaligned_1999`; `dkv64 == g1 == v3` FP32 reference RMS (`0.004148 / 0.004145 / 0.004167`); `inf_rms = 6e-6 .. 1.1e-5`.

## 3. Queued GPU Run (`Job 3` — All-3-Shape `130M + 300M + 520M` 4-Arm 200-Step ABBA Timing, Parity & Gate `(e)` Resume)
- **Job ID**: `3` (`/.pumpkin/bin/sandboxctl status 3`)
- **Tarball**: `/workspace/sr45_a1_dkv64_all3_ab200.tar.gz` (`sha256=3a595be9091647753c8cf65624cd7a90c9468d846b18605a2d042a75cb71902b`, branch `sr-45/a1-dkv64@7d9dc3f78`).
- **Budget**: `{"test_time_adaptation": false}` (`SPEEDRUN_DEFAULT_BUDGET = 9000.0 s`, `hard_wall_s = 10200.0 s`).
- **Expected Result**:
  - Passes Gate `(a)` (`a1_verify.run_smoke_checks`) + Gate `(e)` folded checkpoint key/shape equality and step-2 -> step-4 sharded `ShardedInklingMuonH` resume parity (`|dLoss| <= 1e-4`),
  - Runs 4-arm drift-cancelled `ABBA = (dkv64_0, g1_0, g1_1, dkv64_1)` x `200` steps (`seed=0`, `20` warm-up steps dropped, `max` `ms/step` over 8 ranks) sequentially across `130M` (`~-2.8 ms/step`), `300M` (`~-2.0 ms/step`), and `520M` (`~-26 ms/step`),
  - Rebuilds outer `130M` (`A1_DKV=True`) for `200` clocked steps + checkpoint save + live 8-GPU `torch.inference_mode()` Dev scoring (`ok=True`).

## 4. Next Planned Iteration (Gen-4 `BM=64, BN=64` 2-CTA Occupancy + `exp2` + `ldp_smem` + `ws_bn64`)
- `Job 2` showed why `s3` (`BM=64, BN=64`, `93 KiB` SMEM -> **2 CTAs/SM** on H100 `228 KiB` SMEM when regs `<= 128`, or high warp concurrency with `NST=3` `cp.async`) crushed `bn128` (`1.06 ms` vs `1.96 ms`): `BN=128` halved CTA occupancy and raised register pressure (`254` regs).
- Next step while `Job 3` is queued: engineer **Gen-4 `sr45_attn_dkv64_gen4.py`** combining `s3`/`s3p` (`BM=64, BN=64`) with:
  1. Gen-2's `ldp_smem` `cp.async` (`0` global `LDG` in loop), `uint32` single-predicate `span_n` mask, and `gl.exp2((st - lse) * LOG2E)` (`-50.2%` SASS loop instructions, zero FMA reassociation so `0-ULP` step-1 parity!),
  2. **2-CTA/SM (`<= 128` regs, `4` warps, `<= 112 KiB` SMEM) `BM=64, BN=64`** specialization + **12-warp Warp-Specialized `_ws_dkv_bn64` (`BM=64, BN=64`, `NST=4`, `<= 136 KiB` SMEM)** so `ws_bn64` avoids `BN=128`'s 2x score-matrix register pressure and overlaps `Q+DO` TMA/`cp.async` with 2 consumer warpgroups!
- Pre-packed Gen-3 tarballs also on disk:
  - `/workspace/sr45_a1_dkv64_gen3_smoke.tar.gz` (`sha256=1ace58abab612cb66abd52731d7f2704778c1ed1cb8c15409b3b7664153889e0`)
  - `/workspace/sr45_a1_dkv64_gen3_all3_ab200.tar.gz` (`sha256=aa3c0c14969b6cf233279de5f898813dd020979ca652d6ef7880525e3ec346d3`)
