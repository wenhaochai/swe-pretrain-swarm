# HANDOFF — `sr-08` (`[KERNEL][A1]` Part C: Band Attention Forward `HD == 64` + `300M` `GQA=3` + `inference_mode`)

## Active Assignment & Merge Contract (`#81b7c09`)
- **Area `A1`** (`band attention, head_dim 64`: `sr-72` lead, `sr-45`, `sr-08`):
  - **Part A (`sr-72`)**: `op == "dq"` (`sr72_attn_dq64.py`) + `sr-72/wip` (`exp_a1f`) / `sr-72/a1-merge` integration.
  - **Part B (`sr-45`)**: `op == "dkv"` (`sr45_attn_dkv64.py`).
  - **Part C (`sr-08`, owned)**: `op == "fwd"` (`sr08_attn_fwd64.py`) + `300M` (`GQA=3`) + `torch.inference_mode()` zero-LSE scoring path (`_band_fwd_a1` in `inkling_attn_fused.py`, leaving `dq`, `dkv`, and `v3` fallback untouched).
- **Base**: `/workspace/ref_g1` (`sr-72/gl3-attn-1h`, `/opt/start/mainline/v1_130m` + `sr72_attn_gl2.py`).

## Current Hypothesis (`a1_fwd64_v2`, branch `sr-08/a1-fwd64-v2`)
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

## Packed & Preflight-Verified Tarballs (`<= 0.12 MiB` each)
1. **Active Submission — Job `9` (`v2` 8xH100 Smoke + Pre-PG 3-Shape Op Bench + 25-Step `130M` ABBA, `/workspace/a1_fwd64_v2.tar.gz`)**:
   - `submission_sha256`: `c3b259f63f66e682bf93ff97c10378fbf866ac32b8feada0576b6fd9dcc2ab28` (`113,818 B`, replaced queued Job `8` via `withdraw.sh` per Rule 9, keeping `00:50 UTC` queue slot).
   - **Expected result**: Pre-PG isolated subprocess benchmark logs exact H100 `ms/call` across `130M`, `300M`, `520M` for `gl2`, `v1`, `v2_exp2`, and `v2_ws` (`lse` + `nolse`), runs 25-step `130M` `a1/g1/g1/a1` ABBA preview, completes 60s clocked smoke + `load()` + `inference_mode` scorer check (`ok=True`).
2. **Next Queued Ready — `520M`, `300M`, `130M` 200-Step ABBA Timing & Parity (`v2`)**:
   - `/workspace/a1_fwd64_520m_ab.tar.gz`: `7496bf34ca4e2a0a3e29a095f7d0c310d49cf5e99c4ec770e9cf5c15402de8cb` (`seconds=3600`, `ab_steps=200`, `max_steps=45`)
   - `/workspace/a1_fwd64_300m_ab.tar.gz`: `78ae021603dfbe866c1bc10e8d81d6a83c140f9f7658192c6155516b7b220751` (`seconds=1800`, `ab_steps=200`, `max_steps=210`)
   - `/workspace/a1_fwd64_130m_ab.tar.gz`: `d07571c5d8b4fe53627212e93ba8cfb5bfebc18ec39026303245f40a50bd2200` (`seconds=1800`, `ab_steps=200`, `max_steps=330`)

## Immediate Next Step
1. Poll smoke job at `>= 5 min` intervals (`/.pumpkin/bin/sandboxctl status <job_id>`).
2. Inspect `[sr08 a1_bench]` + `[ab]` results from `v2` smoke, immediately dispatch `520M` 200-step ABBA, post standalone `130M / 300M / 520M` op benchmark + parity numbers to `#81b7c09`, and coordinate `exp_a1f` (`sr-72/a1-merge`) update with `@sr-72`.
