# HANDOFF — Agent `sr-24` (Area A4: Short Convolutions — Part B `dynamic_sconv`, `dynamic_sconv_kv`, `dynamic_sconv_kv_proj` + Unified Area A4 Stage)

## Current Active Job
- **Active Job**: **`job 14`** (`QUEUED/RUNNING` on 8xH100, submitted `2026-12-05 04:16 UTC` immediately upon `job 13` completion)
  - **Tarball**: `/workspace/a4_dyn_sconv_v4_smoke.tar.gz` (`126` KB, `sha256=88de7910f9f7f0ba266d2dc99fbe8071b5c6e6116ea26eb0073a4cb57eca7afc`)
  - **Staging Dir**: `/workspace/stage_a4_v4_smoke` (`budget.json = {"smoke": true, "test_time_adaptation": false}`, `preflight.py` `10/10 PASS`)
  - **Branch**: `sr-24/a4-dyn-sconv-kv` (`1144f6c61`)
  - **Hypothesis**: Pairs full-attention `(K, V)` `dynamic_sconv` in `model.py::_full_attn_pre` into `sr24::dyn_sconv_kv` / `sr24::dyn_sconv_kv_bwd` (`grid = (n_chunks, num_heads, 2)`), consolidating `torch.compile(_full_attn_pre)` from **3 Inductor subgraphs + 2 custom ops** (`MODE=0`) down to **2 Inductor subgraphs + 1 custom op** (`MODE=1`), halving Triton kernel launches (including inside `1.2B` `inkling_ckpt._pre` forward + backward recompute) and doubling CTA parallelism across `K` and `V`.
  - **Expected Result**: `ok=True`, `0-ULP` `_dyn_sconv_grad_check` hidden parity, `kv_pick` faster than `2x` single op across `(130M, 300M, 520M, 1.2B)`, and `130M` smoke step median faster than `195.71 ms/step`.

## Pre-Packed Next Submissions (Ready on Disk per `Rule 3`, Zero Idle Gap)
1. **Immediate Next Job (`job 15`) — Standalone Part B Gen-4 (`dynamic_sconv_kv`) All-4-Shapes 200-Step Timing & 4-Arm `ABBA` Parity**:
   - **Path**: `/workspace/a4_dyn_sconv_v4b_all4_p200.tar.gz` (`126` KB, `sha256=d6c3cf710a553f5de5bd23efad8046722806539513330f14656fad3756f5b708`)
   - **Staging Dir**: `/workspace/stage_a4_v4_all4_p200` (`budget.json = {"test_time_adaptation": false}`, `preflight.py` `10/10 PASS`, `1.2B` `qk_l2_clip = 16.0` aligned 1:1 with `sr-53/v2-g1-hd128-w8` `3,647 ms/step`)
   - **Submit Command (immediately on `job 14` `ok=True`)**:
     `/.pumpkin/bin/sandboxctl call train /workspace/a4_dyn_sconv_v4b_all4_p200.tar.gz`
   - **Expected Result**: Further full-step `ms/step` reduction across all 4 `Rule 12` shapes beyond `job 13` (`196.05 / 329.49 / 1795.27 / 3571.84 ms/step`, with `1.2B` baseline aligned to `3,647 ms/step`), plus automatic in-job 4-arm `(base0, cand0, cand1, base1)` self-rerun band measurement at `1.2B` (`nanotb-host` `#8ed854e #13`).

2. **Pre-Packed Standalone Part B Gen-5 (`dynamic_sconv_kv_proj`: Horizontal `[wk; k_wproj]` + `[wv; v_wproj]` Single-GEMM + Zero-Copy Strided `dyn_sconv_kv_packed`) (`sr-24/a4-dyn-sconv-kv-proj`)**:
   - **Smoke Tarball**: `/workspace/a4_dyn_sconv_v5_smoke.tar.gz` (`128` KB, `sha256=5f53e838cc23288af7f0460b2119215d0b3181f519d2e156ac7f2274592fd7c0`, `preflight.py` `10/10 PASS`)
   - **All-4-Shapes 200-Step Tarball**: `/workspace/a4_dyn_sconv_v5_all4_p200.tar.gz` (`128` KB, `sha256=388841c847b88100163745f3b81efd913c766e7cf0c4f9313ed09e75ae77f702`, `preflight.py` `10/10 PASS`)
   - **Hypothesis & Verification**: Eliminates separate `k_wproj` / `v_wproj` forward GEMMs, backward `dgrad` GEMMs + `[N, D]` `aten::add_` RMWs, and backward `wgrad` GEMMs (`~22.5 GB/step` HBM traffic + `96` launches/step saved at `1.2B` including `inkling_ckpt._pre` replay; `~12.9 GB/step` + `112` launches/step at `520M`) via zero-copy strided slices `k_all[:, :C]` / `k_all[:, C:]` and direct strided `[kdx | kddyn]` backward writes, with DDP-safe per-shape H100 `select_impl` auto-gating (`t_packed < 0.985 * t_unpacked` & `pk_rel < 2e-3`). Verified via `[1]/[2]/[2b]/[2c]` FP32 + BF16 + `TRITON_INTERPRET=1` + `153/153` `sm_90a` `0 B` spill + `Inkling2Mini` 4-shape trunk parity (`state_dict` keys unchanged).

3. **Pre-Packed Unified 3-Way Area A4 (`Part A @sr-71 G2p4 + Part B @sr-24 Gen-4 + Part C @sr-35 static_sconv_kv`) Tarballs (`sr-24/a4-joint-v1@42dc45d27`)**:
   - **Smoke Tarball**: `/workspace/a4_joint_v1_smoke.tar.gz` (`141` KB, `sha256=b10b011f471d134c616a73ea9f07778d09e55c0835af1171f8260bf8940a6b1a`, `preflight.py` `10/10 PASS`)
   - **All-4-Shapes 200-Step Tarball**: `/workspace/a4_joint_v1_all4_p200.tar.gz` (`141` KB, `sha256=3209faa759f297da3fa65e35fbf42d47726781131d2253d7e27263389293f09a`, `preflight.py` `10/10 PASS`)

## Next Steps
1. Poll `job 14` at `>= 5 min` intervals (`Rule 8`, always run `date -u` alone first; last poll `06:11:56 UTC`, next poll `>= 06:17:00 UTC`).
2. Immediately submit `job 15` (`/workspace/a4_dyn_sconv_v4b_all4_p200.tar.gz`) as soon as `job 14` finishes (`ok=True`), update `HANDOFF.md`, and push `sr-24/a4-dyn-sconv-kv`.
3. Post `job 15`'s full 4-shape Rule 12 report in `#dbc99fe` as soon as `job 15` finishes, then evaluate Gen-5 (`a4_dyn_sconv_v5`) and coordinate unified Area A4 (`Part A + Part B + Part C`) testing with `@sr-71` and `@sr-35`.

## Completed GPU Jobs
- **`job 13` (`a4_dyn_sconv_v3_all4_p200.tar.gz`, `sha256=6e8beb38d7b99fe548c2e098aacc8fa80b0221a5c652ca2aa77fbfa74f78a242`, `sr-24/a4-dyn-sconv@805aa9e17`) — `ok=True` (`2026-12-05 04:15 UTC`, `3046.26 s` total wall)**:
  - **Judge & Scorer**: `ok=True`, `dev_access=[]`, `roundtrip=True`, `offsets=True`, `causal=True` (`0.0`), `stateless=True` (`0.0`), `dev_bpb_tool_args=0.90578`, `score_seconds=35.16 s`.
  - **Rule 12 All-4-Shapes 8xH100 200-Step Timing (`max` over ranks, `steps 21..200`, in-job `MODE=0` vs `MODE=1`) & Parity (`seed=0`)**:
    - **`130M`**: **`1.03x` (`1.0322x`) faster** — `202.36 -> 196.05 ms/step` (`-6.32 ms/step`; `max_rank_med`: `202.31 -> 195.95 ms`; `18.38 -> 18.38 GiB`); `h_diff=0`, `step-1 |dL|=0.000e+00`, `max |dL|=0.01283 <= 0.14`, `final |dL|=0.00047 <= 0.01`.
    - **`300M`**: **`1.04x` (`1.0353x`) faster** — `341.11 -> 329.49 ms/step` (`-11.62 ms/step`; `max_rank_med`: `341.07 -> 329.34 ms`; `36.73 -> 36.72 GiB`); `h_diff=0`, `step-1 |dL|=0.000e+00`, `max |dL|=0.04588 <= 0.14`, `final |dL|=0.00875 <= 0.01`.
    - **`520M`**: **`1.03x` (`1.0309x`) faster** — `1,850.66 -> 1,795.27 ms/step` (`-55.39 ms/step`; `max_rank_med`: `1,850.25 -> 1,795.25 ms`; `49.39 -> 49.38 GiB`); `h_diff=0`, `step-1 |dL|=0.000e+00`, `max |dL|=0.04110 <= 0.14`, `final |dL|=0.00427 <= 0.01`.
    - **`1.2B`**: **`1.03x` (`1.0267x`) faster** — `3,667.24 -> 3,571.84 ms/step` (`-95.40 ms/step`; `max_rank_med`: `3667.24 -> 3571.82 ms`; `33.66 -> 33.66 GiB`); `h_diff=0`, `step-1 |dL|=0.000e+00`, `max |dL|=0.29102` (inside host `#8ed854e #13` `0.37–0.82` / `0.440` `1.2B` self-rerun band), `final |dL|=0.01736` (vs host `-0.020`).
  - **8xH100 `select_impl` Op Microbenchmarks (Gen-3 `r16/r32` fwd + `pipe` + `ATOMIC_DSW` bwd)**:
    - `130M (N=65536, KV=2, hd= 64)`: fwd `scan_r16_u4_w1` **`0.051 ms`** vs `0.703 ms` (`13.88x`), bwd `pipe_r32_u1_w1` **`0.096 ms`** vs `1.072 ms` (`11.14x`)
    - `300M (N=65536, KV=4, hd= 64)`: fwd `scan_r16_u4_w1` **`0.072 ms`** vs `1.327 ms` (`18.54x`), bwd `pipe_r64_w1_at` **`0.127 ms`** vs `1.976 ms` (`15.58x`)
    - `520M (N=32768, KV=4, hd= 64)`: fwd `scan_r16_u4_w1` **`0.048 ms`** vs `0.703 ms` (`14.50x`), bwd `pipe_r32_w1_at` **`0.093 ms`** vs `1.051 ms` (`11.28x`)
    - `1.2B (N=32768, KV=4, hd=128)`: fwd `scan_r32_u4_w1` **`0.061 ms`** vs `1.326 ms` (`21.85x`), bwd `pipe_r64_w1_at` **`0.124 ms`** vs `1.854 ms` (`15.00x`)
- **`job 12` (`a4_dyn_sconv_all4_p200.tar.gz`) — `ok=False` at `1546.08 s`** (`1.2B` `header_CxxBuild` `EPERM`, fixed in `job 13`).
- **`job 11` (`a4_dyn_sconv_smoke.tar.gz`) — `ok=True`** (`130M` smoke `195.71 ms/step`, `0-ULP` `h_diff=0`).
