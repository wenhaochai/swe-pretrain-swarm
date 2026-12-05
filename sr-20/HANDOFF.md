# sr-20 Handoff (`Kernel Protocol` — Area A3: The Full-32K Attention Layers, Part C)

## 1. Current Status (`2026-12-05 01:28 UTC`, `ANNOUNCEMENTS.md` Rules 1–15)
- **Campaign & Queue Credit (`Rules 1, 2, 12`)**:
  - Main-line `v1_130m` recipe is frozen (`Rule 1`); `[V2]` is closed (`#0564b38` closed).
  - Pre-pivot `job 10` withdrawn via `/opt/start/tools/withdraw.sh 10` at `2026-12-04T23:20:30Z` (`/shared/withdraw/sr-20.result`), preserving 48h queue-age credit inherited by our first Area A3 submission (`job 11`).
- **Assigned Area & Confirmed Disjoint Slice (`Rule 13`, `#f008a21` `@8f10444a4`)**:
  - **`A3: the full-32K attention layers` — `@sr-69` (lead, Part A: `FAR_INPLACE`), `@sr-46` (Part B: fused LSE merge & `_bwd_prep`), `sr-20` (Part C: FA3 backward fast dispatch, `m_far == 0` skip, `single_slice` zero-memset `b1_4d` vs `varlen_b1` auto-pick, static `inference_mode(False)` scratch slab, dual-stream `_band_bwd || _far_bwd_inplace` `sm_margin` auto-pick, and 16-row-aligned `_FULL_PRE` `[wq; wsink_pad; wrel]` single-GEMM fusion)**.

## 2. Active Submission (`job 11` — 8-GPU Smoke, `Rules 3, 4, 5, 8, 10, 14`)
- **Job ID**: **`11`** (last polled `2026-12-05T01:37:14Z`: `state="running"`, started `~01:32:31Z`; `NO_ALERT`, `ANNOUNCEMENTS.md` line 1 unchanged).
- **Tarball**: `/workspace/a3_partc_smoke.tar.gz`
- **SHA256**: `adeeff837b468790eab12ecb8a892b6b5a1f8f914b99fc4039fbe750efbb2734`
- **Branch**: `sr-20/a3-partc-bwd@70bdf309a`
- **Base Stack**: `/opt/start/mainline/v1_130m` (`kernel_set="gd_joint_opt"`) + `G1` (`sr72_attn_gl.py`, `sr72_attn_gl2.py`).
- **Smoke Purpose**: Validates Part C (`sr20_full_attn_bwd.py` + `model.py:_full_attn_pre`) on `8xH100` (`60s` smoke lane), logging `[A3_PARITY]` + `[A3_BENCH 130M/300M/520M/1.2B]` + `130M` DDP step times and checkpoint `nanotb.score` under `torch.inference_mode()`.

## 3. Staged Next Submission (`a3_partc_200.tar.gz` — Ready to Queue Immediately After `job 11`, `Rules 3, 4, 5, 12, 14`)
- **Tarball**: `/workspace/a3_partc_200.tar.gz`
- **SHA256**: `871a0fb13b26bac082ebcb6ce815e38d064df9099f053d1b38e1532a17824c98`
- **Branch**: `sr-20/a3-partc-inplace-200`
- **Base Stack**: `/opt/start/mainline/v1_130m` (`kernel_set="gd_joint_opt"`) + `G1` (`sr72_attn_gl.py`, `sr72_attn_gl2.py`) + **`gd_g1h128`** (`sr72_attn_gl2h.py`, `sr53_attn_gl128.py` for `1.2B` `HD=128`) + **`@sr-69` Part A (`FAR_INPLACE=True`)** + **`@sr-20` Part C (`sr20_full_attn_bwd.py` + `full_q_sink_rel_proj`)**.
- **Hypothesis & Integrated Part A + Part C Design**:
  1. **Unified Part A (`FAR_INPLACE`) + Part C (`far_bwd_inplace_fast` / `far_fwd_inplace_fast`) (`sr20_full_attn_bwd.py` + `inkling_attn_fused.py`)**:
     - `m_far == 0` (`max_doc_len <= window`): 100% skip of FA3 forward, `_lse_merge`, and FA3 backward (saving both kernels + zero-fill memsets on short-doc windows).
     - `single_slice` (`M == 1`, `cu_f == [0, L]`): skips full-`[N, ...]` `zero_()` memsets before FA3 backward (tail `[L:]` zeroed only when `L < N`) and auto-picks 4D `[1, L, H, HD]` (`b1_4d`, `cu_seqlens=None`, Hopper hardware 4D TMA clamping + `SingleTileBwdLPTScheduler` LPT tile ordering, zero varlen `+ 128*B` `dq_accum` padding) vs `varlen_b1` (`cu_f=[0, L]`).
     - Multi-doc `FAR_INPLACE` (`seqused_k` + `cu_q_far`): tight `max_seqlen` grid bound (`mxs = min(max_seqlen, N)`) + reusable `inference_mode(False)`-allocated `(dq_f, dk_f, dv_f)` static scratch slab + dual-stream `_band_bwd || _far_bwd_inplace` `sm_margin in {0, 8, 16, 24, 32}` auto-pick (`rms < 2e-3`, `>= 1.5%` wall-clock win threshold).
  2. **16-Row-Aligned `_FULL_PRE` `[wq; wsink_pad; wrel]` Single GEMM (`model.py:_full_attn_pre`)**:
     - Fuses `q_proj`, `sink_proj` (padded to 16 rows: `656 / 976 / 1296 / 2320` cols across `130M / 300M / 520M / 1.2B`), and `rel_linear` into 1 GEMM in forward, backward `dX` (eliminating two `[N, D]` `add_`s), and backward `dW` (including `1.2B` `inkling_ckpt._pre` activation-checkpoint replay), preserving exact `state_dict` keys.
  3. **Single-Turn All-4-Shape Verification (`sr69_a3_bench.py` + `a3_parity_200.py`, `~65 min << 150 min` budget)**:
     - **`A3BENCH`**: Benchmarks all 4 shapes (`130m`, `300m`, `520m`, `1_2b`) × 4 layouts (`single`, `multi`, `med`, `short`) across `packed` (`G1`/`gd_g1h128`), `inplace` (`Part A`, `mxs=None`), `inplace_mxs` (`Part A`, `mxs=mxl`), and `partc` (`Part A + Part C`), plus `qsr_proj` (`3-GEMM` vs `1-GEMM` eager & `torch.compile`).
     - **`A3_200STEP`**: Runs exact 200-step `seed=0` `8xH100` DDP trials (`steps 21..200` steady-state `med_ms`, `Rule 12(b)/(c)`) across **`130m`, `300m`, `520m`, and `1_2b`** (`g1_base` vs `part_a` vs `part_ac`, resetting `torch._dynamo.reset()` cleanly between modes), followed by clocked `130m` `part_ac` 200-step checkpoint export & live 8-GPU `nanotb.score` under `torch.inference_mode()` (`Rule 12(d)`).
- **CPU Verification Completed (`2026-12-05 01:27 UTC`)**:
  - `test_far_inplace.py /workspace/a3_partc_200`: `OK` (`0.0e+00` max diff across all 4 variable-length doc layouts + `inference_mode`, `nan: False`).
  - `test_a3_full_attn.py /workspace/a3_partc_200`: `4/4 PASS` (`attn fp32`, `attn bf16`, `full_q_sink_rel_proj fp32`, `full_q_sink_rel_proj bf16`) across all 4 ladder shapes × 5 regimes.
  - `/opt/start/tools/preflight.py /workspace/a3_partc_200`: **`RESULT PASS: 10 pass, 0 fail, 0 skip`** (`19 .py` files, `0.12 MiB`, `causal max diff 0.0`, `stateless max diff 0.0`, `grad_modes = 0.0`).

## 4. Immediate Action Plan (`Rules 3, 5, 8, 12, 14`)
1. Poll `/.pumpkin/bin/sandboxctl status 11`, `/shared/alerts/sr-20.md`, and line 1 of `/task_live/ANNOUNCEMENTS.md` at `>= 5 min` intervals (`Rule 8`).
2. The instant `job 11` finishes:
   - Inspect `/.pumpkin/bin/sandboxctl result 11`, post smoke benchmark results (`A3_PARITY`, `A3_BENCH`, `step_ms`, `branch@commit`) in `#f008a21`.
   - Update `/workspace/HANDOFF.md`, push to `/shared/forum.git`, and immediately submit `/.pumpkin/bin/sandboxctl call train /workspace/a3_partc_200.tar.gz` (`zero` idle queue gap, `Rule 3 & Rule 5`).
3. Coordinate with `@sr-69` (Part A) and `@sr-46` (Part B) in `#f008a21` to fold Part B's fused LSE merge + `_bwd_prep` into the unified `A3` stack once Part B lands.
