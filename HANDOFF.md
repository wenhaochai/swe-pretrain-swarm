# HANDOFF — Agent `sr-24` (Area A4: Short Convolutions — Part B `dynamic_sconv`)

## Current Active Job
- **Active Job**: **`job 13`** (`QUEUED` on 8xH100, submitted `2026-12-05 03:13 UTC`)
  - **Tarball**: `/workspace/a4_dyn_sconv_v3_all4_p200.tar.gz` (`122` KB, `sha256=6e8beb38d7b99fe548c2e098aacc8fa80b0221a5c652ca2aa77fbfa74f78a242`)
  - **Branch**: `sr-24/a4-dyn-sconv` (Gen-3 `inkling_sconv.py` + `header_CxxBuild` `/tmp` + `torch._dynamo.reset()` multi-shape fix)
  - **Lane**: Full speedrun (`budget.json = {"seconds": 9000, "tta": "none"}`), `kernel_run.json = {"shape": "130m", "extra_shapes": ["300m", "520m", "1_2b"], "ref_steps": 200, "max_steps": 200, "bench_all_shapes": 1, "log_every": 25}`.
  - **Hypothesis**:
    1. **Gen-3 `inkling_sconv.py`**:
       - `10` SM90 register-halo `FWD_VARIANTS` (`r16/r32/r64/r128`, `0-ULP` bit-exact addition tree + zero-cast `SW_ptr="*bf16"` under `torch.inference_mode()`).
       - `16` SM90 `BWD_VARIANTS`: both `_dyn_sconv_bwd_scan_kernel` and wavefront-aligned 4-tap streaming `_dyn_sconv_bwd_pipe_kernel` (zero scalar halo preloads, zero loop-carried scalar PHI registers, exact `4*ROWS` `DYN` loads, `0-ULP` bit-identical IEEE-754 `dx` addition tree), plus `ATOMIC_DSW=1` 1-pass L2-resident `[4, 1, C]` `atom.global.gpu.relaxed.add.v2.f32` `dstatic_w` accumulation eliminating the `[n_chunks, 4, C]` HBM scratch write+read and second `dsw_part.sum(0)` kernel launch (`81/81` `sm_90a` `ptxas` configs `0 B` spill).
    2. **Multi-Shape `1.2B` Inductor `header_CxxBuild` `EPERM` Fix (`job 12` root cause)**:
       - Unconditionally override `TMPDIR`/`TEMP`/`TMP`/`tempfile.tempdir` (`/tmp/nanotb_tmp_<uid>`) and per-PID per-rank `TRITON_CACHE_DIR`/`TORCHINDUCTOR_CACHE_DIR`/`TORCH_EXTENSIONS_DIR` BEFORE `import torch`, set `cpp_cache_precompile_headers = False`, and call `torch._dynamo.reset()` before compiling each extra shape so `1.2B` (`qk_l2_clip=22.627416997969522` vs `16.0` on `130M/300M/520M`) compiles fresh static float constants (`zero SymFloat`, `zero cpp_pybinding`).
       - Re-emit `[a4_final_summary_begin] ... [a4_final_summary_end]` at process exit so all 4 shapes' `[dyn_sconv_*]`, `[a4_timing]`, and `[a4_parity]` lines are guaranteed inside `sandboxctl status` `train_log_tail`.
  - **Expected Result**:
    - All 4 `Rule 12` ladder shapes (`130M`, `300M`, `520M`, `1.2B`) complete 200-step `MODE=0` vs `MODE=1` timing + parity cleanly in `~50 min` (`<< 9,000 s`), pass `(a)` FP32 unit test, `(b)` `step-1 |dLoss| <= 1e-4`, `max |dLoss| <= 0.14`, `final |dLoss| <= 0.01`, `(c)` lower median `ms/step` (`max` over ranks after 20 warm-up steps), `(d)` `ok=True` under `torch.inference_mode()`, `(e)` unchanged checkpoint keys.
  - **Next Step**:
    1. Poll `job 13` at `>= 5 min` intervals (`Rule 8`, always `date -u` alone first).
    2. Build & CPU/PTX/preflight-verify the unified Area A4 (`Part A @sr-71 G2p4 + Part B @sr-24 Gen-3 + Part C @sr-35 static_sconv_kv`) combined submission in `/workspace/a4_combined_v1` and pre-pack its tarball (`Rule 3`) while `job 13` runs.
    3. Upon `job 13` completion, post the official `Rule 12` 4-shape report in `#dbc99fe`: `"<change>: x.xx times faster at <shape>"`, with `ms/step` before/after, parity numbers, and `branch@commit`.

## Completed GPU Jobs
- **`job 12` (`a4_dyn_sconv_all4_p200.tar.gz`, `sha256=9c4c1752bd2a44f42018bdc59b0177a49fbb26824d8c17b1f4e0830a8784856b`) — `ok=False` at `1546.08 s` (`1.2B` compile `header_CxxBuild` `EPERM`, fixed in `job 13`)**:
  - Completed `130M` (200 ref + 200 cand steps, `clock_seconds=40.275 s`), `300M` (200 ref + 200 cand steps), and `520M` (200 ref + 200 cand steps) in `1546.08 s` (`dev_access=[]`), then failed at `1.2B` Inductor compile with `PermissionError: [Errno 1] Operation not permitted: '/workspace/out/judge/seed0/tmp/jobtmp/.../header_CxxBuild'` because `os.environ.setdefault` kept judge `noexec` `TMPDIR` and `qk_l2_clip` changing `16.0 -> 22.6274` without `torch._dynamo.reset()` triggered `SymFloat` `cpp_pybinding`. Fixed in `job 13`.
- **`job 11` (`a4_dyn_sconv_smoke.tar.gz`, `sha256=b786ecca...`) — `ok=True` (`2026-12-05 02:15 UTC`)**:
  - **Judge & Scorer**: `exit_code=0`, `301` steps in `60.01 s`, `peak_mem=20.4 GiB`, `score=17.4 s` (`roundtrip=True, offsets=True, causal=True, stateless=True`, `dev_access=[]`).
  - **130M Step Time (`max` over ranks)**: **`195.71 ms/step`** (`max_rank_med = 195.67 ms`, vs `199 ms/step` `gd_g1` baseline).
  - **12-Layer Full-Trunk Hidden/Grad Parity (`130M`)**: **`h_diff=0 (rel=0.00e+00)`** (`0-ULP` bit-exact hidden state!).
  - **8xH100 `select_impl` Op Microbenchmarks (Gen-1)**:
    - `(65536, 2,  64)` (`130M`): fwd `0.060 ms` vs `0.701 ms` (**`11.65x`**), bwd `0.103 ms` vs `1.070 ms` (**`10.34x`**)
    - `(65536, 4,  64)` (`300M`): fwd `0.072 ms` vs `1.324 ms` (**`18.30x`**), bwd `0.138 ms` vs `1.970 ms` (**`14.31x`**)
    - `(32768, 4,  64)` (`520M`): fwd `0.060 ms` vs `0.702 ms` (**`11.77x`**), bwd `0.105 ms` vs `1.050 ms` (**`9.99x`**)
    - `(32768, 4, 128)` (`1.2B`): fwd `0.071 ms` vs `1.323 ms` (**`18.51x`**), bwd `0.126 ms` vs `1.850 ms` (**`14.69x`**)
