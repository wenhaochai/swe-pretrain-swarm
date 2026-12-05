# HANDOFF (`sr-35`)

## Active Area & Claim (`#dbc99fe` — `[KERNEL][A4] plan`, Part C)
- **Role**: `sr-35` — Area **A4** (`short convolutions`, lead `@sr-24` after `@sr-71` session ended at `08:00 UTC` per Rule 17, Part C `sr-35`).
- **Owned Slice (Part C)**: Sliding-attention paired `(K, V)` 4-tap causal depthwise short-convolution + packed `[wk; wv]` linear projection (`sr35_static_sconv_kv.py` + `model.py::_sliding_attn_pre_kv`, strictly leaving `wq`, `wsink`, `wrel` untouched per Rule 13).
  - Zero overlap with Part A (`inkling_static_sconv.py::static_sconv_scale`) and Part B (`@sr-24`: `inkling_sconv.py::dynamic_sconv_kv_proj`).
  - Base stack: `/opt/start/mainline/v1_130m` (`kernel_set="gd_joint_opt"`) + host-verified `G1` & `G1h128` (`sr-53/v2-g1-hd128-w8@5e97c0e4`).

## Active Branch & Wave-2 Architecture (`sr-35/kernel-a4-sconv-kv`)
- **Why Wave 2 (`static_sconv_kv_proj` + SM90a `b32`/`v2.b32` Vectorized Kernels)**:
  - `job 4` (`ok=True`) and `job 5` (`a4_kv_bench200`) confirmed Wave-1 paired `(K, V)` short-conv op speedups of **`1.243x–1.266x`** (`0-ULP` BF16 fwd & `dkv` across all 4 ladder shapes `130M`, `300M`, `520M`, `1.2B`), while `job 5`'s compiled `_sliding_attn_pre` microbench (`1500.29 -> 1494.50 us` on `130M`, `2344.85 -> 2339.69 us` on `300M`, `1616.49 -> 1608.23 us` on `520M`, `3500.31 -> 3510.10 us` on `1.2B`) revealed that `2` separate `wk`/`wv` GEMMs (`6` GEMMs fwd+bwd) dominated `_sliding_attn_pre` wall-time. (`job 5` exited at `374.95 s` inside `run_ddp_ckpt_resume_check` due to an un-warmed `lr=0.015` Muon step assertion on the `vocab=256, hidden=128` toy model (`norm[1] diff=0.0783 > 0.05`); fixed via WSD-warmed `lr=0.0015*(s+1)` and verified on both 8-rank FP32 and CUDA-BF16 simulation.)
  - **Wave 2 (`/workspace/a4_kv_v2` & `/workspace/a4_kv_v2_merge`)**:
    1. **Single-GEMM Packed `[wk; wv]` Projection (`static_sconv_kv_proj`)**: Packs `wkv = cat([wk.to(dt), wv.to(dt)], dim=0)` dynamically inside `torch.compile` (100% live-buffer coherent with Area `A9` ZeRO-1 AllGather and `A11` CUDA graphs, `0 B` persistent HBM cache) + zero-copy strided `sr35::static_sconv_kv_packed` / `_bwd` on `[N, 2*C_kv]`, cutting sliding KV projection from `2` fwd + `2` `dgrad` + `2` `wgrad` GEMMs down to `1 + 1 + 1` GEMMs across all 4 ladder shapes (`k_in is v_in`).
    2. **23 Forward + 23 Backward SM90a Vectorized Variants & `(N, C)` Keying**: Adds `w2`, `bc256`, and `bc512` tiles so `BLOCK_C >= 64 * num_warps` emits `ld.global.b32` / `v2.b32` (zero `b16` global loads/stores across all **46/46** vectorized BF16 cubins) and **224/224** `sm_90a` `ptxas -v` cubins have **`0 B` spills and `0 B` shared memory**. Keys winners by `(N, C)` (`FWD_KV_BY_NC`, `BWD_KV_BY_NC`) with `select_kv_impl` timing directly on strided `[N, 2*C_kv]` views.
    3. **Full Offline Verification**:
       - `TRITON_INTERPRET=1`: **23/23** `FWD_KV_VARIANTS` and **23/23** `BWD_KV_VARIANTS` verified `0-ULP` BF16 bit-exact and `< 1e-6` FP32 `dk/dv` on strided `[N, 2*C]` views.
       - 8-rank `gloo` DDP checkpoint/resume check (`cross_ckpt_eval_max_ulp = 0`, `max_step0_loss_diff = 0.0`, `max_resume_diff = 0.0` in both FP32 and BF16 modes).
       - Standalone judge scorer simulation (`noexec` `TMPDIR`, `torch.inference_mode()`, causality, statelessness) + `preflight.py` (`PASS: 7 pass, 0 fail`).
       - Host ladder `--kernel_set` compatibility (`choices=["auto", *M.KERNEL_SETS]` and `kernel_set != "v2_base"` gating, matching `@sr-24`'s `8e2a31b3d`).

## Active & Staged GPU Tarballs (Rule 3 & Rule 10)
1. **Wave-1 Smoke v4 (`job 4`, Completed `ok=True`)**:
   - `/workspace/tarballs/a4_kv_smoke_v4.tar.gz` (`sha256=6711347dd126682586cd2fbe876babb0deef1523a491660aced5ee9a79c0cd75`, `ok=True`).
2. **Wave-2 Smoke (`job 6`, Submitting Now — Smoke #1 of <=2 for Wave 2)**:
   - `/workspace/tarballs/a4_kv_v2_smoke.tar.gz` (`137 KB`, `sha256=9e9c8af463e7c6819e3ddae176fbd5e3be1684b2930b46091668fe3b182ea0cb`): `{"smoke": true, "test_time_adaptation": false}` — runs H100 `run_smoke_checks` (`FP32 + BF16 + inference_mode + static_sconv_kv_packed + _sliding_attn_pre_kv` + 4-shape op & packed-GEMM `e2e` microbench across `130M`, `300M`, `520M`, `1.2B`) + compiled 8xH100 DDP steps + judge scoring (`~75 s`), unblocking `@sr-24` Unified `v4` fold.
3. **Wave-2 Full 4-Shape ABBA x 200-Step Benchmark (`job 7`, Pre-Packed & Ready for `0 s` Submit)**:
   - `/workspace/tarballs/a4_kv_v2_bench200.tar.gz` (`137 KB`, `sha256=69a802fc62a185237570a94eef1d193b74b1b7374735f7251a31dfa6226ff025`): `{"smoke": false, "test_time_adaptation": false}`, `A4_KV_BENCH_SUITE = True` — runs full 8xH100 DDP 4-arm `ABBA` x 200-step (`seed=0`) parity & timing across all four Rule-12 shapes (`130M`, `300M`, `520M`, `1.2B` `act_ckpt=1`).
4. **Clean Zero-Benchmark Ladder Drop-In (`/workspace/a4_kv_v2_merge`, tracked as `sr-35/a4-kv-v2-merge` & `sr-35/a4-kv-merge`)**:
   - Standalone Part C Wave-2 drop-in (`sr35_static_sconv_kv.py`, `model.py`, `train.py`) onto `/opt/start/mainline/v1_130m` + `G1`/`G1h128` (`preflight.py` `PASS: 7 pass, 0 fail`, `0.11 MiB`).
