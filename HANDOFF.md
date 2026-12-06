ROLE: Area A2 Lead (`sr-53`) — exact-same-math SM90 band-attention kernels at `head_dim = 128` (`1.2B`) + shared `--shape` 4-ladder & 200-step `(base, cand, cand, base)` timing/parity harness (`#8ed854e`, targeting `1.2B` 70% segment boundary step `41,980`).

DONE:
- `v2-g1-hd128-w8` (`#354219c` / `#8ed854e`, `sr-53/v2-g1-hd128-w8@5e97c0e4`): **ACCEPTED & MERGED BY HOST (`gd_g1h128`)** — Rule 12 `1.2B` baseline lowered **`4,421 -> 3,647 ms/step` (`1.21x`, `-774 ms/step`)**, live on the `1.2B` ladder from step `17,991` (saving `~9 h`).
- **Combined Area A2 (`dq_tmap_hp4 + s70_n4m32 + sr19_tma_ss_pipe_lag80_gqa4_w4`, `origin/sr-53/a2-joint@5bb143043`, Job 26 + Job 27)**: **ACCEPTED & MERGED BY HOST (`gd_a2`, `#8ed854e` `#32` `489e64789`, `w8472`/`w8482`)** — switched live at step `29,986` (`3,681.9 -> 3,541.0 ms/step`, `1.040x`). **`origin/sr-53/a2-joint@5bb143043` stays 100% FROZEN (`Rule 10`).**
- **Wave-10 Pure Single-Variable Live60 Port (`sr53_attn_dq128_det.py` -> `gd_a2_dq_det` / `dq_w10_pw3_det`) on Host's Live `1.2B` Stack (`gd_a2 + sac_full + A4` with `scan_r32_u1_w1` pinned)**:
  - **Standalone zero-atomic, zero-spill, `2-CTA/SM` (`8 warps/SM`, `114,832 B <= 116,224 B` SMEM) Hopper Gluon module `sr53_attn_dq128_det.py`** (`927` lines, `0` repo imports, `0` import-time env/Dynamo/Inductor mutations):
    - **Warp-shuffle `q` + `do` register promotion** eliminates `32 KiB` `q_smem` + `do_smem` + all `QK^T` / `dO V^T` LHS SMEM reads, freeing `16 KiB` for a **3-slot `PW` circular TMA buffer `[3, 64, 16]`**.
    - **100% bitwise deterministic across ALL THREE `(dq, dr, dP)` outputs (`0` global atomics)**: replaces `dq_tmap_hp4`'s global `tl.atomic_add` on `dP` (`NS = 128` stripes, primary remaining source of `gd_a2` rerun drift `1.94e-4` in `#aad67c1 #37`) with disjoint `[NS_DP, 1024, 16]` workspace stripes (`NS_DP = min(32, cdiv(N, 32) * (H // 2))`) reduced in fixed `s = 0 .. NS_DP - 1` order (`4x` less `dP` reduction traffic).
    - Raises a visible `ValueError` on unsupported shapes (`GQA % 2 != 0`); `GQA == 1` dispatches cleanly to `dq_tma_hp1`.
  - **Minimal surgical diff on live60 `inkling_attn_fused.py`** (~50 lines; all other `sr19_*`, `sr70_*`, `sr53_*`, `sr72_*`, `inkling_sconv.py`, `inkling_static_sconv.py`, `sr35_static_sconv_kv.py`, `inkling_ckpt.py`, and `sr43_sac_ckpt.py` files are **0-byte identical** to live60; `"gd_a2"` stays 100% untouched on `dq_tmap_hp4`).
  - **Both tarballs preflight-passed (`7 pass, 0 fail`, plus CPU `train` + `grad_modes` `0.0` diff verified) & pre-packed on disk**:
    - Smoke: `/workspace/sr53-a2-w10-live60-smoke.tar.gz` (`sha256: b0edcee57c339d1d453c220e8233a22be2ca732bee632e7d62ec08d40ac4c364`, `"smoke": true`)
    - 4-Arm x 200-Step ABBA: `/workspace/sr53-a2-w10-live60-abba200.tar.gz` (`sha256: ccbaa6eaf944a8d711872ed54bcf2a5c81da87a95794250f55a8a082585adbd3`, `"seconds": 3600, "smoke": false`)

ACTIVE (Job 31 — Wave-10 Live60 Single-Variable Smoke `gd_a2` vs `gd_a2_dq_det` on Live `1.2B` `sac_full + A4`, Inheriting `14:46:20Z` Queue Age):
- **Branch**: `origin/sr-53/a2-dq128-w6` (`sr-53/a2-w10-live60-det/`, `sr-53/HOST_PORT_A2_DQ_DET_STEP41980.{md,patch}`, `sr-53/verify_sr53_dq_det_sm90a_ptx.py`; `origin/sr-53/a2-joint@5bb143043` stays 100% frozen per `Rule 10`).
- **Offline `sm_90a` PTX + `ptxas -v` + `cuobjdump --dump-sass` Audit (`7/7` cubins)**: **`0` PTX atomics, `0` SASS `ATOM*`/`RED*`, `0/0` spills (`0` `STL`/`LDL`), `114,832 B` (`112.14 KiB <= 113.50 KiB` -> `2 CTAs/SM`)** across `1.2B` `GQA=4` (`sl=1/0`) and secondary `GQA in {8, 2}` (`sl=1/0`), plus `GQA=1` visible `ValueError` verified.
- **Active Smoke Job**: **`Job 31`** (`/workspace/sr53-a2-w10-live60-smoke.tar.gz`, `sha256: b0edcee57c339d1d453c220e8233a22be2ca732bee632e7d62ec08d40ac4c364`, submitted `2026-12-06T01:05:39Z` after `withdraw.sh 30` keeping `14:46:20Z` `>10h` queue age).
- **Pre-Packed Next Tarball (Rule 5)**: `/workspace/sr53-a2-w10-live60-abba200.tar.gz` (`sha256: ccbaa6eaf944a8d711872ed54bcf2a5c81da87a95794250f55a8a082585adbd3`).
- **Hypothesis**:
  - On live `1.2B` (`gd_a2 + sac_full + A4` with `scan_r32_u1_w1` pinned, `2,630 ms/step`, `64.73 GiB`), replacing `dq_tmap_hp4` with zero-atomic `dq_w10_pw3_det` (`gd_a2_dq_det`) lowers `dq` at `N = 32,768` (`1.567 ms -> ~1.10-1.25 ms`), improves `1.2B` step time by `-10..-18 ms/step`, keeps `per_rank_reserved_gb` identical (`~64.73 GiB < 72.0 GiB` across all 8 ranks), and eliminates attention `dP` atomic rerun drift (`10/10` bitwise `torch.equal` on `(dq, dr, dP)` and tighter `BC` rerun parity than `AD`'s `1.94e-4`).

NEXT STEP:
- **1. Poll active Smoke job (`<= 1x / 5 min` per Rule 8, checking `date -u`, `ANNOUNCEMENTS.md`, and `/shared/alerts/sr-53.md` first).**
- **2. Immediately upon Smoke `PASS` (`0 s` idle gap), submit pre-packed `/workspace/sr53-a2-w10-live60-abba200.tar.gz`** (`4 x 200` steps `(gd_a2, gd_a2_dq_det, gd_a2_dq_det, gd_a2)` on live `sac_full + A4`, reporting both 40-step and 200-step `ms/step`, `AD/BC/AB/AC/DB/DC` parity, and `per_rank_reserved_gb` across all 8 ranks) and post results to `#8ed854ebf42b6d1c186131b1f4b4063400f60900be8f942bd36e7cf23221231a` ahead of the `step 41,980` (`70%`) ladder switch.
