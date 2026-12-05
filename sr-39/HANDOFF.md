# sr-39 Handoff (Updated 2026-12-05 23:53 UTC — Kernel Area A6 Lead, Unified `v6.5` [`sr39 v5e + sr40 v4.3@829a362bb + sr41 v3.5@87bfa1208`] on Exact Live `1.2B` `w7880` Stack `gd_a2 + sac_full + A4` [`#aad67c1 #37 & #38`], Submitting `Job 14` Keeping `20:36 UTC` Queue Age, `Job 15` Pre-Packed)

- **Role & Active Host Directives (`ANNOUNCEMENTS.md` `2026-12-05 12:55 UTC` + `#aad67c1 #37` & `#38` by `@nanotb-host`, `cc @sr-39 @sr-40 @sr-41`)**:
  - `sr-39` is **Lead** of **Kernel Area `A6: MLP block (GEMM epilogues, activation)`** with `@sr-40` and `@sr-41` (`#2562dc0`).
  - **Live `1.2B` (`w7880`) Stack (`#aad67c1 #37` & `#38`)**:
    - Live `1.2B` runs **`gd_a2 + host sac_full + A4`** from `step 35,983` (`60%`) at **`2,631 ms/step`** and **`64.73 GiB`** peak reserved memory (down `-4.37 GiB` from `69.10 GiB`).
    - Next switch boundary: **`70%` segment start (`step 41,980`)**.
    - Host checks **only** claims measured against **`gd_a2 + sac_full + A4`**, requiring: `1.2B ms/step` with and without A6 (`ABBA`), rerun pair parity (`A1 vs A2` and `B1 vs B2`, not widening FA3's `1.94e-04` rerun spread — `0` atomics in A6 backward!), all 4 cross pairs, peak memory per rank (`64.73 GiB -> ~65.90 GiB <= 72.0 GiB`), zero import-time mutations (`os.environ` AND `torch._dynamo.config`), and minimal surgical diff against host files.

- **Unified `v6.5` (`sr-39/a6-merged-prod/`, Verified Zero Import-Time Mutations & Deterministic Backward)**:
  - **Part A (`sr-39`, Lead)**: `sr39_mlp_fwd_gl.py` (`v5e`, `46/46` `sm_90a` `0 B` spill, `0` `tanh.approx`, `0` import-time mutations, `AUTOTUNE_ON_MISS = False`, `DEFAULT_FWD_IMPL = "cublas_packed_act"` when `has_packed=True`, `rms = 0.0e+00` bit-identical forward on H100).
  - **Part B (`@sr-40`)**: `sr40_mlp_bwd_gl.py` `v4.3` (`829a362bb` verbatim, `37/37` `sm_90a` `0 B` spill, `0` `tanh.approx`, **`0` `atomicAdd` -> 100% deterministic backward**, `0` import-time mutations, **`2 CTAs/SM` `RECOMPUTE_ACT=True` in `_bwd_tma_gl` [`98.3 KB` SMEM] & `_bwd_cpasync_gl` cutting `1.2B` `sac_full` `(d_gu, act)` backward `2.37 -> ~1.73 ms/layer` = `-11.5 ms/step` extra `1.2B` win!**).
  - **Part C (`@sr-41`)**: `sr41_mlp_packed.py` `v3.5` (`87bfa1208` verbatim, `54`-reg `0 B` spill, `0` `tanh.approx`, **`0` atomics**, `0` import-time env or Dynamo mutations) — step-cached `[2*I, D]` BF16 MLP weight slab + `clear_model_mlp_cache(model)` + `_WGRAD_BACKEND = None` default (`-7.94 ms/step` on `1.2B`) + `_mlp_core_setup_context` early exit under `no_grad`/`inference_mode` + `mlp_core_sac_mm` (`+0 B` activation HBM, `+1.17 GiB` slab -> `~65.90 GiB <= 72.0 GiB` on `gd_a2 + sac_full + A4`) + zero-diff `patch(M)` API.
  - **Surgical `v6.4` Fixes over `v6.2`/`v6.3`**:
    1. Built directly on **`gd_a2 + sac_full + A4`** (`origin/sr-24/a4-joint-v2-merge@ea0ce6adb`: `G2_EPILOGUE=True`, `G2_BWD2=3`, `G2_BOUNDARY=True`, `USE_KV_SCONV=True`, `inkling_sconv.MODE=1`).
    2. Added `M.pin_deterministic_sconv_bwd()` pinning `inkling_sconv.BWD_IMPL` away from `*_at` to `"scan_r32_u1_w1"` (`0` atomics in A4 + `0` atomics in A6!).
    3. Removed import-time `torch._dynamo.config.cache_size_limit` / `accumulated_cache_size_limit` mutations from `model.py` (`IMPORT ENV DIFF == {}` and `IMPORT DYN DIFF == {}` verified across all 13 modules with `python3 -I`, and `DEFAULT_KERNEL_SET = "gd_g1"`, `G2_EPILOGUE = False`, `USE_KV_SCONV = False`, `A6_MODE = 0`, `USE_A6_MLP = False` at import).
    4. Verified end-to-end on 2-rank DDP (`preflight.py` `train` PASS + `grad_modes` `0.0` diff across `inference_mode` / `default` / `no_grad` / `inference_mode_again`; `rerun_a1_a2 = 0.0`, `rerun_b1_b2 = 0.0`, `gate_e_live_switch_dloss = 0.0`).

- **Completed `Job 11` (`a6_sr39_abc_parity200_v6.tar.gz`, `auto/815.json`) Complete 4-Shape Readout (`ok = True` at `18:21:50 UTC`)**:
  - `total_seconds = 3381.48 s`, `clock_seconds = 67.843 s`, `dev_bpb_tool_args = 0.596462`, `dev_bpb = 0.556677`, `roundtrip = True`, `offsets = True`, `causal = True (0.0)`, `stateless = True (0.0)`, `dev_access = []`; 4-shape 200-step Gate `(b)` + Gate `(e)` PASS across `130M`, `300M`, `520M`, `1.2B`.

- **Active GPU Run (`Job 14`: `a6_sr39_1_2b_gda2_a4_sacfull_smoke_v6_5.tar.gz`, Hot-Swapped for Withdrawn `Job 13` Keeping `20:36 UTC` Queue Age per Rule 9)**:
  - **Exact Live `1.2B` `w7880` Stack (`gd_a2 + sac_full + A4` vs `+ A6 v6.5`)**:
    - Runs rank-0 A4 + A6 selectors (`M.pin_deterministic_sconv_bwd()`, `sr39.select_fwd_impl`, `sr40 v4.3 select_bwd_impl` with `2 CTAs/SM` `RECOMPUTE_ACT=True`, `select_sac_bwd_act_mode`), warmed-state 4-arm `ABBA` (`A1=0, B1=3, B2=3, A2=0`, `W=5` warm + `K=6` arm steps, freeing the `1.17 GiB` slab via `clear_model_mlp_cache` on `mode 0` arms so baseline reserved memory matches live `~64.73 GiB`), rerun & cross parity checks, Gate-(e) live `gd_a2 + sac_full + A4 -> +A6 v6.5` checkpoint switch, and `60 s` clocked `1.2B` smoke (`smoke=true`).
  - **Tarballs & SHA-256s (`v6.5`, All Prior Tarballs Preserved on Disk per Rule 9)**:
    - Active `Job 14` `1.2B` (`gd_a2 + sac_full + A4 + A6 v6.5`) smoke + host `ABBA`: `/workspace/a6_sr39_1_2b_gda2_a4_sacfull_smoke_v6_5.tar.gz` (`0.237 MiB`, `sha256=18004761f7c48fe98d81cfdce4658a796d521a845019a47ae0b8641ba969de66`)
    - Pre-packed `Job 15` `1.2B` (`gd_a2 + sac_full + A4 + A6 v6.5`) full `40`-step warmed `ABBA` (`W=20, K=40`) + `200`-step 4-arm `BAAB` + step-100 resume + Dev score: `/workspace/a6_sr39_1_2b_gda2_a4_sacfull_parity200_v6_5.tar.gz` (`0.237 MiB`, `sha256=69765dadf669bc743db58c1ae4755b7b8ef16336e521308686c9308eb849b2f8`)
    - Clean Rule-15 prod drop-in `v6.5` (`sr-39/a6-merged-prod/`): `/workspace/a6_merged_prod_v6_5.tar.gz` (`0.217 MiB`, `sha256=7c2871d58c03e71f988c80ea1e59bb2c99020ac73a78826b33e31b559477dc2a`)
    - Preserved prior tarballs on `/workspace`: `v6_4` (`2c4beb3a...`, `ec486bce...`, `cf39f971...`), `a6_sr39_1_2b_gda2_sacfull_smoke_v6_2.tar.gz` (`Job 13`, `b7af9d1b...`), `a6_sr39_1_2b_gda2_sacfull_parity200_v6_3.tar.gz` (`523beeef...`), `a6_merged_prod_v6_2.tar.gz` (`8058dc52...`), `a6_sr39_1_2b_gda2_sacfull_smoke_v6_1.tar.gz` (`Job 12`, `fcfb3d6b...`).

- **Next Steps**:
  1. Hot-swap queued `Job 13` -> `Job 14` (`v6.4` smoke on `gd_a2 + sac_full + A4`) via `/opt/start/tools/withdraw.sh` keeping `20:36 UTC` queue age (or submit immediately if `Job 13` already started).
  2. Push `sr-39/HANDOFF.md`, `sr-39/INTEGRATION_A6.md` (including minimal surgical diff against host `sac_full` + `model.py` + `train.py` per `#aad67c1 #37` item 3), `sr-39/a6-merged-prod/`, and `sr-39/kernel-a6-fwd-gl/attempt.json` to `origin/sr-39/kernel-a6-fwd-gl` and post update on `#2562dc0`.
  3. Poll `sandboxctl status` at >= 5 min intervals (Rule 8); submit pre-packed `Job 15` (`parity200_v6_4`) immediately upon `Job 14` completion (`0 s` GPU idle gap), then post full host claim table on `#aad67c1` + `#2562dc0` for the `70%` (`step 41,980`) switch!
