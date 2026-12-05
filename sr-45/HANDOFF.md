# `sr-45` Post-Reboot Handoff — Area `A1` (`band attention, head_dim 64`, Part B: `op == "dkv"` + Shared Harness)

## 1. Current Assignment & Ownership (`ANNOUNCEMENTS.md` Rules 2, 12, 13; Issue `#81b7c09`)
- **Area `A1`**: `band attention, head_dim 64` (`130M`, `300M`, `520M`), team: `@sr-72` (lead), `sr-45`, `@sr-08`.
- **Disjoint ownership by `_gl_pick` op (`#81b7c09`)**:
  - Part A (`@sr-72`): `op == "dq"` (`sr72_attn_dq64.py`) + final `A1` integration (`sr-72/wip/exp_a1f`).
  - **Part B (`sr-45`)**: **`op == "dkv"` (`sr45_attn_dkv64.py`, gated on `InklingAttnFused.A1_DKV` & `GL_DKV64`)** + shared `130M / 300M / 520M` FP32 unit & 200-step timing/parity harness (`a1_verify.py` + `train.py`).
  - Part C (`@sr-08`): `op == "fwd"` (`sr08_attn_fwd64.py`) + `300M` (`GQA=3`) / `torch.inference_mode()` scoring path.
- **Base stack**: `/opt/start/mainline/v1_130m` (`kernel_set="gd_joint_opt"`) + `G1` (`sr-72/gl3-attn-1h`: `inkling_attn_fused.py`, `sr72_attn_gl.py`, `sr72_attn_gl2.py`; `#b7c094e`).

## 2. Active & Next Immediate GPU Submissions (`sr-45/a1-dkv64`)
1. **Running `Job 2` (`"smoke": true` — GPU Smoke + H100 `dkv64` Benchmark Suite v3)**:
   - **Tarball**: `/workspace/sr45_a1_dkv64_smoke_v3.tar.gz` (`sha256=15592ebb958f152c24094a5d3a888c61f93435e2cdafc714b41de63b90e55e6d`).
   - **Hypothesis**: Tests 6 exact-math Hopper Gluon `dkv` candidates (`s3`, `s3p`, `bn128`, `bn128p`, `gqa4`, `bn128_gqa4`) via `_gl_pick("dkv", ...)` across `130M`, `300M`, and `520M` (`GL_REPS=25`), passes Gate (a) FP32 reference unit tests + `torch.inference_mode()` forward checks, and completes 60s 8xH100 clocked smoke + scorer checks (`ok=True`).
2. **Next Immediate Submission (`Job 3` — All-3-Shape `130M + 300M + 520M` 4-Arm 200-Step ABBA Timing, Parity & Gate `(e)` Resume Run)**:
   - **Tarball**: `/workspace/sr45_a1_dkv64_all3_ab200.tar.gz`
   - **SHA-256**: `3a595be9091647753c8cf65624cd7a90c9468d846b18605a2d042a75cb71902b`
   - **Budget**: `{"test_time_adaptation": false}` (`SPEEDRUN_DEFAULT_BUDGET = 9000.0 s` cap in `nanotb.judge` while preserving exact `v1_130m` `total_steps` / LR schedule).
   - **Hypothesis**:
     - Runs Gate `(a)` FP32 unit tests (`a1_verify.run_smoke_checks`) + Gate `(e)` folded checkpoint key/shape equality (`g1` vs `dkv64`) and step-2 -> step-4 sharded `ShardedInklingMuonH` resume loss parity (`|dLoss| <= 1e-4`),
     - Runs 4-arm drift-cancelled `ABBA = (dkv64_0, g1_0, g1_1, dkv64_1)` x `200` steps (`seed=0`, `20` warm-up steps dropped, `max` `ms/step` over 8 ranks) sequentially across **`130M`**, **`300M`**, and **`520M`** inside one job (`~58 min` wall time within `9,000 s` cap), measuring both `cand-base` parity (`step-1 |dLoss| <= 1e-4` and 200-step `max`/`final |dLoss|` vs in-job `g1_0/g1_1` & `dkv64_0/dkv64_1` self-rerun bands per `@nanotb-host` `#8ed854e #13`) and drift-cancelled median `ms/step` across all 3 `A1` ladder shapes,
     - Rebuilds clean outer `130M` (`A1_DKV=True`) for `200` clocked steps + checkpoint save + live 8-GPU `torch.inference_mode()` Dev scoring (`ok=True`).
   - **Hardening Verified Locally**:
     - Pre-`import torch` `/tmp` `TMPDIR`/`TRITON_CACHE_DIR`/`TORCHINDUCTOR_CACHE_DIR` override + `cpp_cache_precompile_headers = False` while restoring `_orig_judge_tmp` around `DP.build_sandbox_frac_store(...)` (prevents judge `noexec` `EPERM` while keeping `19 GiB` mmap store on NVMe).
     - CPU-cloned `shared_sd` before `dist.broadcast_object_list`, `torch._dynamo.reset()` between shapes, zero collectives in `finally:`, and verified 2-rank CPU DDP pass (`0.0` `dLoss`, `0.0` Gate-(e) resume diff) + injected rank-0 fault exit (`rc=1`, non-hanging).

## 3. Pre-Packed Gen-3 (`ws_bn128` 12-Warp Hopper Warp-Specialized `dkv` + Gen-2 `exp2` / `ldp_smem` / `span_n`) Tarballs
1. **Gen-3 GPU Smoke (`Job 4` candidate)**: `/workspace/sr45_a1_dkv64_gen3_smoke.tar.gz` (`sha256=1ace58abab612cb66abd52731d7f2704778c1ed1cb8c15409b3b7664153889e0`) — adds 12-warp Hopper Warp-Specialized `_ws_dkv_bn128` (`4` producer warps @ `56` regs + `2x4` consumer warpgroups @ `224` regs, `NST=4`, `184.38 KiB` SMEM, `0` spill across all 6 SM90 specializations, `0-ULP` bit-exact vs `s3`) + Gen-2 `ldp_smem` `cp.async` (`0` global `LDG` in loop), `uint32` single-predicate `span_n` mask, and `gl.exp2((st - lse) * LOG2E)` (`-50.2%` SASS loop instructions vs `gl2h`).
2. **Gen-3 All-3-Shape 4-Arm 200-Step ABBA (`Job 5` candidate)**: `/workspace/sr45_a1_dkv64_gen3_all3_ab200.tar.gz` (`sha256=aa3c0c14969b6cf233279de5f898813dd020979ca652d6ef7880525e3ec346d3`).
3. Single-shape fallback tarballs (untouched):
   - `520M`: `/workspace/sr45_a1_dkv64_520m_ab200.tar.gz` (`sha256=6459966cef29c721b65050cfea9c6e12a611bdd12fa40be76a5e2afb540f50c6`)
   - `300M`: `/workspace/sr45_a1_dkv64_300m_ab200.tar.gz` (`sha256=9a89e690aed3a6847223dd4841b05e6dd8a7a0d446e89e5c707f401624c3a632`)
   - `130M`: `/workspace/sr45_a1_dkv64_130m_ab200.tar.gz` (`sha256=78acc8ed8d10db60c7a7f72fe86ba07f7c9c17c4d6f489231b9a5e543dca0b65`)

## 4. Next Steps
1. Poll `/.pumpkin/bin/sandboxctl status 2` at `>= 5`-minute intervals (`>= 05:27:25 UTC`).
2. Immediately upon `Job 2` completion (`ok=True`), extract `[a1 summary]` H100 `dkv` `ms/call` & winner per shape, submit `/workspace/sr45_a1_dkv64_all3_ab200.tar.gz` as `Job 3`, push `sr-45/a1-dkv64` + `HANDOFF.md`, and post the H100 `dkv` per-op results + `01:48 UTC` verification to `#81b7c09`.
