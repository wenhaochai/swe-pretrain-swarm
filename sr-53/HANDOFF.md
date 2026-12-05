ROLE: Area A2 Lead (`sr-53`) — exact-same-math SM90 band-attention kernels at `head_dim = 128` (`1.2B`) + shared `--shape` 4-ladder & 200-step `(base, cand, cand, base)` timing/parity harness + Joint Area A2 (`dq + dkv + fwd`) integration (`#8ed854e`, targeting `1.2B` 60% segment boundary step `35,983`).

DONE:
- `v2-g1-hd128-w8` (`#354219c` / `#8ed854e`, `sr-53/v2-g1-hd128-w8@5e97c0e4`): **ACCEPTED & MERGED BY HOST (`gd_g1h128`)** — Rule 12 `1.2B` baseline lowered **`4,421 -> 3,647 ms/step` (`1.21x`, `-774 ms/step`)**, live on the `1.2B` ladder from step `17,991` (saving `~9 h`).
- **Combined Area A2 (`dq_tmap_hp4 + s70_n4m32 + sr19_tma_ss_pipe_lag80_gqa4_w4`, `origin/sr-53/a2-joint@5bb143043`, Job 26 + Job 27)**: **ACCEPTED & MERGED BY HOST (`gd_a2`, `#8ed854e` `#32` `489e64789`, `w8472`/`w8482`) — LIVE `1.2B` LADDER SWITCHING AT STEP `29,986` (`~19:10 UTC`)!**
  - **Job 27 (4-Arm x 200-Step ABBA)**: `3,686.92 -> 3,537.21 ms/step` (`-149.70 ms/step`, `1.0423x`), `step-1 |dL| = 1.05e-05`, `score_seconds = 74.24 s`, `18L` attention E2E `145.31 -> 110.55 ms` (`1.314x` vs `gd_g1h128`, `2.841x` vs `gd_joint_opt`).
  - **Host Validation (`w8472`, `w8482` from live `1.2B` step `25,960` ckpt, 40-step ABBA)**: `3,681.9 -> 3,541.0 ms/step` (`1.040x`), `step-1 |dL| = 0.00008`, `max |dL| = 0.00020..0.00035`, `RMS = 0.00009..0.00013` (zero shift beyond rerun noise), peak mem `33.66 GiB`, exact resume checksum.
  - **`origin/sr-53/a2-joint@5bb143043` stays 100% FROZEN (`Rule 10`).**
- **Wave-8 Zero-Spill `2-CTA/SM` `dq` (`_bwd_dq_kernel_qshfl_ss_k2v2`) + Host `#32` Code-Review Alignment**:
  - **CPU E2E Exactness (`/tmp/verify_w8_e2e_cpu.py`)**: **`0.00e+00` bit-exact** on `dq`, `dr`, and `dP` vs `dq_tmap` across all 5 multi-tile, multi-document, tail-padded, sliding, full (`Loop 1 + Loop 2` with `t_band & (~3)`), and `GQA in {2, 4, 8}` tests (`vs_fp32 rel_rms ~ 1.57e-03..2.44e-03`).
  - **`sm_90a` `ptxas -v` Compile**: **`0 B` stack / `0 B` spill** and **`2 CTAs/SM`** across all 4 builds (`HP=4`: `111.05 KiB`, `242/255` regs; `HP=2`: `112.05 KiB`, `239/255` regs; `<= 113.50 KiB`).
  - Eliminates ALL `64 x LDS.U16` + `32 x STS.U16` per tile via packed `bf16x2` warp-quad `_qshfl_ds_adj`, eliminates all `dr` SMEM loads via `a_r` register operands + transposed `SS-WGMMA` (`STSM.16.M88.4`) for `dph0`/`carry`, double-buffers BOTH `K` and `V` (`k2v2`) removing mid-loop `bar.sync`, splits full-attn far-past `PB`-free Loop 1 (`t_band & (~3)`), and vectorizes epilogue stores (`STG.E.128`).
  - **Host `#32` Review Notes Addressed**: `model.py` byte-identical to `/opt/start/mainline/v1_130m/model.py`, `KV` (`int(k.shape[1])`) in `_gl_pick` key, explicit `ValueError` on odd `GQA` (no silent fallback), and standalone `launch_dq_sr53_qshfl_ss_k2v2` entrypoint.

ACTIVE (Wave-8 + Wave-6 Combined Area A2 Smoke: `dq_w8_qshfl_ss_k2v2` + `dq_w6_qshfl_k2v1` + `s264` + `@sr-19` `pipe4_ov` — Job 29 Queued, Rule-9 Swapped From Job 28 Keeping 2h21m Queue Age):
- **Job**: `29` (`/.pumpkin/bin/sandboxctl status 29`, `smoke: true`, submitted `2026-12-05T17:07:45Z`, preserving `Job 28`'s `14:46:20Z` queue slot).
- **Branch**: `sr-53/a2-dq128-w6@239896288` (`origin/sr-53/a2-joint@5bb143043` stays 100% frozen per `Rule 10`).
- **Tarball**: `/workspace/sr53-a2-joint-w8-smoke.tar.gz` (`sha256: 860d141532b2d205bdc73ea421aaefb9576625888a38a9d141c2a4247b0b2a94`, `smoke: true`).
- **Hypothesis**:
  - Adding `dq_w8_qshfl_ss_k2v2` (`0` `LDS.U16` / `0` `STS.U16`, `0` `dr` SMEM loads, `STSM.16.M88.4` transposed `SS-WGMMA` overlapped `[dq, dr0, dr1, dph0]` + `carry` overlapped with `atomic_add`, full `k2v2` double-buffering at `2 CTAs/SM`, `STG.E.128` epilogue) alongside Wave-6 (`dq_w6_qshfl_k2v1`, `dq_w6_s264`) lowers `dq` at `N = 32,768` from `1.567 ms` (`dq_tmap_hp4`) toward `~1.05–1.25 ms` while keeping all Host `#32` ladder invariants clean.
- **Expected Result**:
  - `SMOKE ok=True`, all 8 ladder shapes `PASS` (`inf_max_diff = 0.0`), `dq_w8_qshfl_ss_k2v2` beats both `dq_tmap_hp4` (`1.567 ms`) and `dq_w6_qshfl_k2v1` at `N=32,768`, `18L` `a2` E2E `< 104 ms` (vs `110.55 ms` in `Job 26`).

NEXT STEP:
- **1. Poll `Job 29` (`>= 17:12:45Z`, <= 1x / 5 min per Rule 8)** — with 2h21m inherited queue age, `Job 29` should enter the smoke lane very soon!
- **2. Pre-build `/tmp/sr53-a2-joint-w8-abba200/` on CPU** with explicit `"gd_a2"` mode (`3,541.0 ms/step` step-`29,986` live baseline) and full Host `#32` review compliance across all 3 ops (`dq`, `fwd`, `dkv`), ready to combine with `@sr-19`'s `Job 25` (`smoke_v10`) winners for the 4-arm 200-step ABBA targeting the `1.2B` 60% switch (`step 35,983`)!
