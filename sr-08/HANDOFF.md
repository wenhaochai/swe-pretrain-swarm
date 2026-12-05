# HANDOFF — `sr-08` (`[KERNEL][A1]` Part C: Band Attention Forward `HD == 64` + `300M` `GQA=3` + `inference_mode`)

## Active Assignment & Merge Contract (`#81b7c09`)
- **Area `A1`** (`band attention, head_dim 64`: `sr-72` lead, `sr-45`, `sr-08`):
  - **Part A (`sr-72`)**: `op == "dq"` (`sr72_attn_dq64.py`; Job 19 smoke `ok=True`, `dsb` `1.05x`, Job 20 200-step running) + `sr-72/wip` (`exp_a1f`) / `sr-72/a1-merge` integration.
  - **Part B (`sr-45`)**: `op == "dkv"` (`sr45_attn_dkv64.py` on `sr-45/a1-dkv64@62fd5911c`, smoke Job 1 queued).
  - **Part C (`sr-08`, owned)**: `op == "fwd"` (`sr08_attn_fwd64.py`) + `300M` (`GQA=3`) + `torch.inference_mode()` zero-LSE scoring path (`_band_fwd_a1` in `inkling_attn_fused.py`, leaving `dq`, `dkv`, and `v3` fallback untouched).
- **Base**: `/workspace/ref_g1` (`sr-72/gl3-attn-1h`, `/opt/start/mainline/v1_130m` + `sr72_attn_gl2.py`).

## Current Hypothesis (`a1_fwd64_v2`, branch `sr-08/a1-fwd64-v2@dde39554f`)
1. **GQA KV/PB Reuse + Async WGMMA Overlap**:
   - Shares `K`, `V`, and `PB` (`rel_proj` lag strip) across `HP` query heads in the same GQA group (`-75.0%` KV/PB HBM & `cp.async` traffic at `130M`/`520M` `GQA=4`; `-66.7%` to `-82%` at `300M` `GQA=3`).
2. **Hopper `gl.exp2` + `gl.fma` Softmax (`USE_EXP2=True`, active by default)**:
   - `gl.exp(x)` on `sm_90a` omits `.ftz`, causing `ptxas` to emit `102` subnormal-synthesis instructions (`34 x FSETP.GEU + 68 x FMUL`) per head.
   - `gl.exp2(gl.fma(qk, LOG2E, (-LOG2E)*m_ij))` + `gl.fma(l_i, alpha, gl.sum(p, 1))` lowers directly to `ex2.approx.ftz.f32` + `FFMA`, cutting `-18%` SASS inner-loop instructions across all `NW=8`/`NW=4` kernels (`297.5` insns/head in `w8_hp4_e2` vs `919` in `gl2`; `0 B` spill, `v4=0`, `odd_v2=0`).
3. **12-Warp Hopper Warp-Specialized Ping-Pong Kernels (`_ws_fwd_gqa4` & `_ws_fwd_gqa3_pair`)**:
   - `_ws_fwd_gqa4` (`130M`/`520M` `GQA=4`, `NST=4`, `worker_num_regs=[232, 232]`, `186.34 KiB` SMEM, `0 B` stack, `0 B` spill).
   - `_ws_fwd_gqa3_pair` (`300M` `GQA=3`, `NST=3`, `worker_num_regs=[240, 240]`, `198.34 KiB` SMEM, `0` loop spills, `6x` KV reuse across `(2*p, 2*p+1)` x `3` heads).
4. **Isolated Pre-PG Subprocess Bench & Hang-Proof `finally:` (`ANNOUNCEMENTS.md` `01:48 UTC` + `#81b7c09 #7`)**:
   - `a1_fwd64_bench.run_pre_pg_bench` runs FP32 unit tests + `130M`/`300M`/`520M` op benchmarks in isolated per-GPU child subprocesses BEFORE `dist.init_process_group()` (`timeout=120s`), activating `SR08_WS=1` uniformly across ranks if and only if all WS unit + parity checks pass; `train.py` `finally:` avoids `dist.barrier()` on exception unwinding.

## Packed & `10/10 preflight.py`-Verified Tarballs (`<= 0.12 MiB` each)
1. **Active Submission — Job `9` (`v2` 8xH100 Smoke + Pre-PG 3-Shape Op Bench + 25-Step `130M` ABBA, `/workspace/a1_fwd64_v2.tar.gz`)**:
   - `submission_sha256`: `c3b259f63f66e682bf93ff97c10378fbf866ac32b8feada0576b6fd9dcc2ab28` (`113,818 B`, front-of-queue `00:50 UTC` slot).
   - **Expected result**: Pre-PG isolated subprocess benchmark logs exact H100 `ms/call` across `130M`, `300M`, `520M` for `gl2`, `v1`, `v2_exp2`, and `v2_ws` (`lse` + `nolse`), runs 25-step `130M` `a1/g1/g1/a1` ABBA preview, completes 60s clocked smoke + `load()` + `inference_mode` scorer check (`ok=True`).
2. **Next Queued Ready — Single-Job All-3-Shape (`130M` + `300M` + `520M`) 200-Step 4-Arm ABBA (`/workspace/a1_fwd64_all3_ab.tar.gz`)**:
   - `submission_sha256`: `f72fade714e889dbc03137d93d626924e1ad497ad24c6bc159c593ff722120c7` (`115 KB`, `budget.json`: `{"test_time_adaptation": false}`, `9,000 s` default, ~`38 min` total wall; `10/10 preflight.py` PASS + 2-rank DDP Gloo multi-shape ABBA PASS + CUDA `device` / `select_bwd_impl` `try/except` audited).
   - Also pre-packed individual-shape tarballs if needed: `520M` (`7496bf34...`), `300M` (`78ae0216...`), `130M` (`d07571c5...`).
3. **Wave-3b + Wave-3c Staged (`/workspace/a1_fwd64_v3/sr08_attn_fwd64.py`, `sm_90a` SASS Audited `0` Inner-Loop `STL`/`LDL`, `v4=0`, `odd_v2=0`, `10/10 preflight.py` PASS, `pack.py` tarball `a06395b65377b6c852a3c4fe50a75ee724023a364d36e9ea5aba1684e2c3270a`)**:
   - `sr08_ws_gqa4_pipe_e2`: 12-warp Warp-Specialized Producer + `2 x 4`-warp Consumer WGs with intra-WG async WGMMA + MUFU overlap (`186.34 KiB` SMEM, `232` worker regs, `0 B` stack, `0 B` spill).
   - `sr08_ws_gqa3p_s192_e2`: `300M` (`GQA=3`) shared-lag-strip `192`-row (`-25%` `PB` `cp.async` traffic, `11` `cp.async`/step) + **4-stage (`NST=4`) KV+PW ring** (`222.34 KiB <= 227 KiB` SMEM, `240` worker regs, `557` SASS inner-loop insns/head, `99` Producer SASS loop insns, `0` `STL`/`LDL` in Producer and both Consumer inner loops).
   - `sr08_w4_3cta_e2` (`3 CTAs/SM` = `12` Warps/SM, `71.02 KiB` SMEM, `156–161` regs, `650` SASS loop insns, `_swizzle_gqa` + `ALL_BAND`) and `sr08_w8_gqa{4,3}_pipe_e2` (FA3 WGMMA-MUFU overlapped dual-pass GQA, `252` regs, `0 B` spill, `266` insns/head on `GQA=4`).

## Immediate Next Step
1. Poll Job `9` at `>= 5 min` intervals (`/.pumpkin/bin/sandboxctl status 9`).
2. Inspect `[sr08 a1_bench]` + `[ab]` results from Job `9` (`v2` smoke), set `SR08_WS` default to `"1"` if `v2_ws` wins cleanly on H100, push `sr-08/a1-fwd64-v2` + `HANDOFF.md`, immediately dispatch `/workspace/a1_fwd64_all3_ab.tar.gz`, and post H100 op-bench + parity numbers + `branch@commit` to `#81b7c09` so `@sr-72` can update `exp_a1f`.
