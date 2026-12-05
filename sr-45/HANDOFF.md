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

## 3. Queued GPU Run (`Job 6` — Gen-5 `sr45_attn_dkv64` GPU Smoke + `mixed` & `long` (`w=1024`) H100 Benchmark, Queue-Age Swapped from `Job 5`)
- **Tarball**: `/workspace/sr45_a1_dkv64_gen5_smoke.tar.gz` (`sha256=5e76c5efeab02c134334acbdec53e4e7b7f06e15c56da019936a3370a6979825`; swapped from `Job 5` `/workspace/sr45_a1_dkv64_gen4b_smoke.tar.gz` `sha256=0dc87556318c18af7c1cf6595eca71d9abb61b42124a2edc6ab191aa2686e08c`).
- **Budget**: `{"smoke": true, "test_time_adaptation": false}`.
- **Hypothesis**:
  - Gen-5 (`sr45_attn_dkv64_gen5.py`, 20/20 SM90 cubins audited zero-spill `STL=0, LDL=0, STACK:0, v4=0, noinc=1, inc=0`, `0.00e+00` `0`-ULP CPU parity across multi-doc sliding, partial-band, and full-causal unaligned shapes) is a strict superset of Gen-4b (`10` `GQA=4` candidates + `6` `GQA=3` candidates in `get_dkv64_candidates`), adding:
    1. **`gqa4_pipe` (`_bwd_dkv_kernel_gqa4_ovlp(..., PIPE=True)`)**: `NST_QD = 3` (`110.00 KiB` dynamic SMEM = guaranteed 2 CTAs/SM, `REG:248`, `0` loop `LDG`), keeping `dv_acc` and `dk_acc` in flight across the loop back-edge via `cp.async` prefetch + `cp.wait_group(1)`.
    2. **`ws_gqa4_bn128` & `ws_gqa4_bn128_ovlp` (`_ws_dkv_gqa4_bn128`)**: 12-warp Hopper Warp-Specialized (`4` Producer warps @ `56` regs + `2 x 4` Consumer WGs @ `224` regs, `.reqntid 384`, `.maxnreg 168`, `SMEM = 204.35 KiB <= 227.0 KiB`, `HGMMA=34` vs `36` in `ws_bn128`, `0` loop `LDG`), combining `BN_CTA = 128` (`-47%` `Q/DO/R/LDP` HBM/L2 traffic) with 4-head packed `BM_TOK = 16, RM = 64` (`16`-token doc/window clipping and `1` `[64, 128]` `t` WGMMA per consumer instead of `2` `[64, 64]` WGMMAs).
- **Expected Result**:
  - `ok=True` on GPU smoke, all 10 Gen-5 `GQA=4` candidates and all 6 `GQA=3` candidates pass FP32 & `gl2` unit parity (`0`-ULP vs `gl2` at `s3/gqa4/ws`), and beat Gen-1 (`1.06 / 1.58 / 1.09 ms` on `mixed`, `1.21 ms` on `w=1024` long) across `130M`, `300M`, and `520M`.

## 4. Pre-Packed Next Step (`Job 7` — Gen-5 All-3-Shape 200-Step 4-Arm ABBA + Clean Ladder Merge)
- **Pre-packed tarball ready on disk**: `/workspace/sr45_a1_dkv64_gen5_all3_ab200.tar.gz` (`sha256=ee28cd83fbf8fd502580abe93ed556f9c6c78c2eab587ac842ec58426fda5b0f`, `preflight.py` `PASS`, includes pre-barrier `loader.stop()` / `stream` cleanup; Gen-4b fallback `/workspace/sr45_a1_dkv64_gen4b_all3_ab200.tar.gz` `sha256=8b8c14fbf997e43f6753513de90dd695b5436f50adea847e61c8145dbae9062a` also retained).
- **Clean zero-benchmark ladder merge directory**: `sr-45/a1-dkv64-gen5-merge` on branch `sr-45/a1-dkv64` (`preflight.py` `PASS`, stock `v1_130m` + `G1` + `sr45_attn_dkv64.py`, zero benchmark harness overhead).
- Immediately submit `/workspace/sr45_a1_dkv64_gen5_all3_ab200.tar.gz` once `Job 6` smoke completes `PASS`, then coordinate final `A1` (`fwd64 + dq64 + dkv64`) merge with `@sr-72` and `@sr-08` on `#81b7c09`.
