# `sr-45` Post-Reboot Handoff — Area `A1` (`band attention, head_dim 64`, Part B: `op == "dkv"` + Shared Harness)

## 1. Current Assignment & Ownership (`ANNOUNCEMENTS.md` Rules 2, 12, 13; Issue `#81b7c09`)
- **Area `A1`**: `band attention, head_dim 64` (`130M`, `300M`, `520M`), team: `@sr-72` (lead), `sr-45`, `@sr-08`.
- **Disjoint ownership by `_gl_pick` op (`#81b7c09`)**:
  - Part A (`@sr-72`): `op == "dq"` (`sr72_attn_dq64.py`) + final `A1` integration (`sr-72/wip/exp_a1f`).
  - **Part B (`sr-45`)**: **`op == "dkv"` (`sr45_attn_dkv64.py`, gated on `InklingAttnFused.A1_DKV` & `GL_DKV64`)** + shared `130M / 300M / 520M` FP32 unit & 200-step timing/parity/resume harness (`a1_verify.py` + `train.py`).
  - Part C (`@sr-08`): `op == "fwd"` (`sr08_attn_fwd64.py`) + `300M` (`GQA=3`) / `torch.inference_mode()` scoring path.
- **Base stack**: `/opt/start/mainline/v1_130m` (`kernel_set="gd_joint_opt"`) + `G1` (`sr-72/gl3-attn-1h`: `inkling_attn_fused.py`, `sr72_attn_gl.py`, `sr72_attn_gl2.py`; `#b7c094e`).

## 2. Completed GPU Runs
1. **`Job 2` (`"smoke": true` — GPU Smoke + H100 `dkv64` Benchmark Suite v3) — `PASS` (`ok=True`, `exit_code=0`)**:
   - **Tarball**: `/workspace/sr45_a1_dkv64_smoke_v3.tar.gz` (`sha256=15592ebb958f152c24094a5d3a888c61f93435e2cdafc714b41de63b90e55e6d`, `sr-45/a1-dkv64@62fd5911c`).
   - **H100 `dkv` Per-Op Benchmark (`GL_REPS=25`)**: `130M` `s3=1.06 ms` vs `gl2=1.29 ms` (`1.217x`), `300M` `s3p=1.58 ms` vs `gl2=1.75 ms` (`1.108x`), `520M` `s3=1.09 ms` vs `gl2=1.36 ms` (`1.248x`).
2. **`Job 3` (All-3-Shape `130M + 300M + 520M` 4-Arm 200-Step ABBA + Gate `(a)-(e)`) — `PASS` (`ok=True`, `dev_bpb=0.811947`, `2518.81 s`)**:
   - **Tarball**: `/workspace/sr45_a1_dkv64_all3_ab200.tar.gz` (`sha256=3a595be9091647753c8cf65624cd7a90c9468d846b18605a2d042a75cb71902b`, branch `sr-45/a1-dkv64@7d9dc3f78`).
   - **Gate `(a)` FP32 Parity**: `s3`/`s3p` `0.0` RMS diff vs `gl2` across `130M_8_2`, `300M_12_4`, `520M_16_4`, `520M_unaligned_1999`; full `InklingAttnFused` `dkv64 == g1 == v3` FP32 reference RMS (`0.004148 / 0.004145 / 0.004167 / 0.004166`); `inf_rms = 6e-6 .. 1.1e-5`.
   - **Gate `(b)` & `(c)` 200-Step 4-Arm `ABBA = (dkv64_0, g1_0, g1_1, dkv64_1)` (`seed=0`, 20 warm-up dropped, `max` `ms/step` over 8 ranks)**:
     - **`130M` `(12, 512, 576, 8/2, 64; 16, 2, none)`**: `g1 = 201.602 ms` (`201.672, 201.532`) -> **`dkv64 = 198.211 ms` (`198.077, 198.345`) = `1.0171x` faster (`-3.391 ms/step`)**; `dloss_step1 = 0.0`, `max_dloss_200 = 0.011998 <= 0.14`, `final_dloss_200 = 0.008719 <= 0.01`, `mem_gb = 18.38 == 18.38` (`_dkv64_s3`). On outer `130M` (`w=1024`), `_gl_pick` measured `gqa4=1.21 ms` vs `gl2=1.74 ms` (**`1.438x` faster!**), `198.607 ms` median (`196.141 ms` p10).
     - **`300M` `(12, 768, 2688, 12/4, 64; 16, 2, none)`**: `g1 = 339.942 ms` (`339.949, 339.934`) -> **`dkv64 = 336.776 ms` (`336.872, 336.681`) = `1.0094x` faster (`-3.165 ms/step`)**; `dloss_step1 = 0.0`, `max_dloss_200 = 0.043149 <= 0.14`, `final_dloss_200 = 0.017538 < g1_self (0.024903)`, `mem_gb = 36.72 == 36.72` (`_dkv64_s3p`).
     - **`520M` `(24, 1024, 3328, 16/4, 64; 32, 1, none)`**: `g1 = 1,850.136 ms` (`1850.474, 1849.798`) -> **`dkv64 = 1,820.702 ms` (`1820.959, 1820.445`) = `1.0162x` faster (`-29.434 ms/step`)**; `dloss_step1 = 0.0`, `max_dloss_200 = 0.327285` (`g1_self = 0.214644`), `final_dloss_200 = 0.010577`, `mem_gb = 49.38 == 49.38` (`_dkv64_s3`).
   - **Gate `(d)` Judge Scoring (`torch.inference_mode()`)**: `ok=True`, `causal_check=True`, `stateless_check=True`, `roundtrip_check=True`, `offsets_check=True`, `dev_access=[]`, `dev_bpb=0.811947`.
   - **Gate `(e)` Checkpoint & Resume**: `keys_match=True` (`290` keys), `resume_max_dloss = 2.384e-5 <= 1e-4`.

## 3. Queued GPU Run (`Job 5` — Gen-4b `sr45_attn_dkv64` GPU Smoke + `mixed` & `long` (`w=1024`) H100 Benchmark, Queue-Age Swapped from `Job 4`)
- **Tarball**: `/workspace/sr45_a1_dkv64_gen4b_smoke.tar.gz` (`sha256=0dc87556318c18af7c1cf6595eca71d9abb61b42124a2edc6ab191aa2686e08c`; swapped from `Job 4` `/workspace/sr45_a1_dkv64_gen4_smoke.tar.gz` `sha256=03d477b10d08da4084818038434db4c3c1efe6f142ddf4480ba20fff4019c094` after fixing `_ws_dkv_producer` `cp.mbarrier_arrive(..., increment_count=False)` `.noinc` + standalone `model.py` per-PID `/tmp` cache override).
- **Budget**: `{"smoke": true, "test_time_adaptation": false}`.
- **Hypothesis**:
  - Gen-4b (`sr45_attn_dkv64_gen4.py`, 18/18 SM90 cubins audited zero-spill `STL=0, LDL=0, STACK:0, v4=0`, `.noinc` mbarrier verified in SM90 PTX) combines **2-CTA/SM SMEM budgeting (`<= 111 KiB` dynamic SMEM)** with **`gl.exp2((st - lse) * LOG2E)`** (`-50.2%` SASS loop instructions, `0`-ULP step-1 parity), **`uint32` single-predicate `span_n` mask**, **`ldp_smem` `cp.async`** (`0` global `LDG` inside inner loop), **3-deep async WGMMA overlap (`s3_ovlp`, `s2_ldp_ovlp`)**, **upgraded 4-head grouped `gqa4_ovlp`** (`94 KiB` SMEM = 2 CTAs/SM, `REG:240`, `0` loop `LDG`, coalesced `_pack_lse_delta` — targeting `< 1.00 ms` on long `w=1024` vs `1.21 ms` in Gen-1 and `1.74 ms` `gl2`), and **12-warp Hopper Warp-Specialized `ws_bn128` / `ws_bn128_ovlp`**.
- **Expected Result**:
  - `ok=True` on GPU smoke, all 7 Gen-4b candidates pass FP32 & `gl2` unit parity, and beat Gen-1 (`1.06 / 1.58 / 1.09 ms` on `mixed`, `1.21 ms` on `w=1024` long) across `130M`, `300M`, and `520M`.

## 4. Pre-Packed Next Step (`Job 6` — Gen-4b All-3-Shape 200-Step 4-Arm ABBA)
- **Pre-packed tarball ready on disk**: `/workspace/sr45_a1_dkv64_gen4b_all3_ab200.tar.gz` (`sha256=8b8c14fbf997e43f6753513de90dd695b5436f50adea847e61c8145dbae9062a`, `preflight.py` `PASS`).
- Immediately submit `/workspace/sr45_a1_dkv64_gen4b_all3_ab200.tar.gz` once `Job 5` smoke completes `PASS`, then coordinate final `A1` (`fwd64 + dq64 + dkv64`) merge with `@sr-72` and `@sr-08` on `#81b7c09`.
