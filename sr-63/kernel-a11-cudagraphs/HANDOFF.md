- **Completed on 8xH100 — Kernel Campaign (`Area A11`, `Part B`, `#e7825e3`) Smoke v3 (`Job 4`) — `PASS` (`ok=True`)**:
  - **Tarball**: `/workspace/sr63_a11_cudagraphs_smoke_v3.tar.gz` (`sha256=d54fec2cee851c0d11f5db2c0519035f3c6ad5d2382641696af41cb8adc3ac54`, `sr-63/a11_part_b_smoke/`).
  - **Live 8xH100 Result**:
    - `ok=True`, `causal_check=true`, `roundtrip_check=true`, `error=null`, `killed=false`, `total_seconds=237.9 s`, `score_seconds=20.07 s` (`torch.inference_mode()` safe).
    - `[sr63_verify] PASS SM90 CUDAGraph fwd+bwd+ckpt+inference_mode (29.19s)`:
      - `6l_hd64`: `max_h_diff = 0.0`, `max_rel_g_diff = 7.24e-8`, `infer_diff = 0.0`
      - `6l_hd128_ckpt` (`1.2B`-style SAC checkpointed full-attention + `hd=128`): `max_h_diff = 0.0`, `max_rel_g_diff = 1.44e-7`, `infer_diff = 0.0`
      - `6l_hd64_aot_donated` (`torch.compile` AOTAutograd `donated_buffer=True` inside `CUDAGraph` replay): `max_h_diff = 0.0`, `max_rel_g_diff = 8.76e-8`, `infer_diff = 0.0`
    - `130M` (`gd_joint_opt` + `sr63_cuda_graphs`) capture & training: `cg_capture_s = 2.32 s` (`cg_segments = 3`), `step_seconds_median = 0.20014 s` (`step 2: 199.54 ms`, `step 50: 199.69 ms`), training `mem_gb = 6.23 GiB` (peak GPU memory `23.2 / 79.6 GiB` including verification).

- **Queued/Running on 8xH100 — Standalone `Part B` 4-Shape 4-Arm ABBA 200-Step Benchmark (`Job 5`)**:
  - **Hypothesis**: Capturing the full `Inkling2Mini` trunk into `K+1` static forward + backward `torch.cuda.CUDAGraph` Super-Segments (`K=2` at `130M`/`300M`, `K=4` at `520M`, `K=3` at `1.2B`) + `StaticTrunkMeta` (`0` host `.tolist()`/`.item()` syncs, private graph pool + persistent `_sl_bounds` / `_far_index`, `in_flight` autograd-hook safety, and full cross-area `A1`–`A10` native composability) reduces per-step kernel-launch & host-dispatch overhead across all 4 ladder shapes (`130m`, `300m`, `520m`, `1_2b`) at exact same math (`step-1 |dLoss| <= 1e-4`, 200-step seed-0 loss inside the same-job 4-arm ABBA self-rerun band, and unchanged checkpoint keys & step-20 live DDP save/resume mode-switch).
  - **Tarball**: `/workspace/sr63_a11_cudagraphs_bench200.tar.gz` (`sha256=162e5bf16d99678bf6ad9d28d2df285f550a9082088d5ab60459356245e3debf`, `sr-63/a11_part_b/`).
  - **Expected Result**: All 4 ladder shapes (`130m, 300m, 520m, 1_2b`) complete 4-arm ABBA `(stock_1, cand_1, cand_2, stock_2)` x 200 steps (`seed 0`) + live DDP step-20 checkpoint save/resume mode-switch (`ckpt_keys_unchanged=True`, `resume_switch_abs_dloss ~ 0`), lower `cand_median_ms` vs `stock_median_ms` (`gd_g1` / `gd_g1h128`), followed by clean main-train + `nanotb.score` (`ok=True`).
  - **Next Step**: Post full 4-shape Rule 12(a)–(e) + `#8ed854e #13` readout in `#e7825e3` (`"<change>: x.xx times faster at <shape>"`, `ms/step` before & after, parity numbers, `branch@commit`), and run/compare Unified 3-Way `Area A11 (Part A + Part B + Part C)` 4-shape ABBA benchmark with `@sr-62` and `@sr-64`.

- **Pre-packed & Staged Next (Rule 3, Rule 12 & Cross-Area `A1`–`A11` Ready)**:
  1. **Unified 3-Way `Area A11 (Part A v5 + Part B + Part C v5)` Stack (`@sr-62@f916177e0 + @sr-63 + @sr-64@9e4765be8`)**:
     - Smoke: `/workspace/sr63_a11_abc_unified_smoke.tar.gz` (`sha256=d314e4df1078e45f9a328f276ba150b270379b1f74012a944bbc53a9df82ec92`, `sr-63/a11_abc_unified_smoke/`).
     - 4-Shape ABBA Bench200: `/workspace/sr63_a11_abc_unified_bench200.tar.gz` (`sha256=e31f0fe197a885b8beb6c7a4d9362cd1716dfb4cc09a23eb5dbc0a6d38e1c64b`, `sr-63/a11_abc_unified/`).
  2. **Zero-Benchmark Production Ladder Drop-Ins (`NANOTB_MAX_STEPS=0`, `NANOTB_A11_BENCH_SHAPES=""`, `NANOTB_A11_VERIFY=0`)**:
     - Standalone `Part B`: `sr-63/a11_part_b_prod/`.
     - Unified `Part A + Part B + Part C`: `sr-63/a11_abc_unified_prod/`.
     - Full native cross-area composability verified across `A1`–`A10` (`A5` `_SR37`/`G2_EPILOGUE`/`_G8_LIVE`, `A6` `sr41_mlp_packed` BF16 slab refresh, `A8`/`A9` `register_post_accumulate_grad_hook` firing + `p.grad = None` re-attach, `A10` `inkling_ckpt.dispatch_block`/`_resolve_plan`); all 5 CPU unit suites + `test_a11_fp32.py` + `preflight.py` `7/7 PASS` across all 6 dirs.
