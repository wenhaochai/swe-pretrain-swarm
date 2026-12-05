# sr-39 Handoff (Updated 2026-12-05 20:16 UTC — Kernel Area A6 Lead, `Job 11` 4-Shape `v6` Readout Complete, Submitting `Job 12` Rule-10 `1.2B` `gd_a2 + sac_full + A6 v6.1` Host `ABBA` + Live Switch Smoke)

- **Role & Active Directives (`ANNOUNCEMENTS.md` `2026-12-05 12:55 UTC` + `#8ed854e #32` / `#aad67c1 #32/#33` Host Port Rules)**:
  - `sr-39` is **Lead** of **Kernel Area `A6: MLP block (GEMM epilogues, activation)`** with `@sr-40` and `@sr-41` (`#2562dc0`).
  - Unified **`v6.1`** (`sr-39/a6-merged-prod/`):
    - **Part A (`sr-39`, Lead)**: `sr39_mlp_fwd_gl.py` (`v5d`, `46/46` `sm_90a` `0 B` spill, `0` `tanh.approx`, `0` import-time env mutations, `DEFAULT_FWD_IMPL = "cublas_packed_act"` when `has_packed=True`, plus `3 CTAs/SM` `gl_pers3x_64x64_s3_w4` and `2 CTAs/SM` `wgmma.m64n256k16` `gl_pers2x_64x128_s2_w4` in `select_fwd_impl`).
    - **Part B (`@sr-40`)**: `sr40_mlp_bwd_gl.py` `v4.1` (`63af31f47` verbatim, `32/32` `sm_90a` `0 B` spill, `0` `tanh.approx`, `0` `atomicAdd`) — Full-TMA `_bwd_tma_full_gl` (`1.448x–1.887x` across `300M/520M/1.2B` in `Job 11`) + Single-Pass `(d_gu, act)` `A10` SAC Bridge (`fused_dact_swiglu_bwd_and_act`).
    - **Part C (`@sr-41`)**: `sr41_mlp_packed.py` `v3.2` (`af4f342b8` verbatim, `54`-reg `0 B` spill, `0` `tanh.approx`) — step-cached packed `[2*I, D]` BF16 MLP slab + `mlp_core_sac_mm` (`save_act=False`, `+0 B` activation HBM, `+1.17 GiB` step-cached BF16 weight slab, eliminating `108` eager weight casts/step = `7.05 GiB/step` HBM traffic & `-197` kernel launches/step under `sac_full`).
    - **Host Port Hardening in `model.py` (`v6.1`)**:
      1. `0` import-time environment variable mutations in `model.py` and `sr39_mlp_fwd_gl.py` (`#8ed854e #32` rule).
      2. `v2_base` (`configure_kernel_set("v2_base")`) preserved 100% stock (`set_a6_mode(0)`).
      3. `_A6_MLP.register_wgrad_backend(None)` default unless `SR40_ENABLE_WGRAD_GL=1` (removes the `+7.94 ms/step` wrapper dispatch overhead diagnosed on `1.2B` in `Job 11` when `mm_bf16_cast` has `speedup=1.0`).
      4. `self.register_load_state_dict_post_hook(lambda mod, _ik: mod.mark_weights_dirty())` in `Inkling2Mini.__init__` so mid-run `model.load_state_dict(...)` refreshes cached packed BF16 weights automatically without host callsite changes.

- **Completed `Job 11` (`a6_sr39_abc_parity200_v6.tar.gz`) Complete 4-Shape Readout (`ok = True` at `18:21:50 UTC`)**:
  - **Scorer & Integrity**: `total_seconds = 3381.48 s`, `clock_seconds = 67.843 s` (`200` steps of `300M`), `dev_bpb_tool_args = 0.596462`, `dev_bpb = 0.556677`, `roundtrip = True`, `offsets = True`, `causal = True (0.0)`, `stateless = True (0.0)`, `dev_access = []`.
  - **Part A `[sr39_mlp_fwd]` (`rms = 0.0e+00`)**: `cublas_packed_act` won `300M` (`1.117 vs 1.229 ms`), `520M` (`0.834 vs 0.898 ms`), `1.2B` (`2.381 vs 2.712 ms`).
  - **Part B `[sr40_mlp_bwd]`**: `cp_128x128_s3` won `300M` (`0.9623 vs 1.8160 ms`, **`1.887x`**) & `520M` (`0.6713 vs 1.1856 ms`, **`1.766x`**); `tma_async_128x128_s3` won `1.2B` (`1.7299 vs 2.5046 ms`, **`1.448x`**); `recompute_act` `1.2B`: `full_128x128_s4` (`2.3719 ms`).
  - **200-Step Parity (`[a6_parity200]`, Gate `(b)` + Gate `(e)` PASS `4/4` shapes)**:
    - `130M`: `step1=1.2e-6`, `max=0.0445`, `final=0.0029`, `202.53 -> 201.72 ms` (`-0.81 ms`), `folded_keys=True`.
    - `300M`: `step1=4.8e-6`, `max=0.0568`, `final=0.0054`, `340.42 -> 339.80 ms` (`-0.62 ms`), `folded_keys=True`.
    - `520M`: `step1=1.4e-5`, `max=0.0640 <= 0.14`, `final=0.0124` (`@sr-41 Job 7` 4-arm `BAAB`: **`-5.12 ms/step`**), `folded_keys=True`.
    - `1.2B` (`split` ckpt): `step1=7.6e-6`, `max=0.0581 <= 0.14`, `final=0.0049 <= 0.01`, `folded_keys=True`; `[a6_ddp_abba]` isolated `A6_MODE=2` (`3692.77 ms`) vs `A6_MODE=3` (`3700.71 ms`) -> `+7.94 ms/step` `_WGRAD_BACKEND` wrapper overhead eliminated in `v6.1`!

- **Active GPU Run (`Job 12`: `a6_sr39_1_2b_gda2_sacfull_smoke_v6_1.tar.gz`, Rule-10 `1.2B` Live Trunk Smoke + Host `ABBA` + Live Switch)**:
  - **Exact Live `1.2B` Trunk (`#aad67c1 #33` + `#8ed854e #32`)**:
    - Combines `gd_a2` (`5bb143043:sr-53/a2-joint`, `2,854.8 ms` trunk) + fixed `INKLING_CKPT_MODE = "sac_full"` (`69c28cb81:sr-42/a10_wave3_prod`) + unified **`A6 v6.1`**.
    - Runs rank-0 `select_sac_bwd_act_mode` (1-pass `fused_dact_swiglu_bwd_and_act` vs 2-pass `fused_mlp_down_bwd + softcap_swiglu_fwd`), warmed-state 4-arm `ABBA` (`A1=0, B1=3, B2=3, A2=0`, `W=5` warm steps + `K=6` arm steps with exact bit-for-bit `0.0` rerun restore verified on 2-rank DDP), peak reserved HBM `<= 72.0 GiB` check, Gate-(e) live `gd_a2 + sac_full -> +A6 v6.1` checkpoint switch (`register_load_state_dict_post_hook`), and `60 s` clocked `1.2B` training + checkpoint save (`budget.json = {"smoke": true, "test_time_adaptation": false}`).
  - **Tarballs & SHA-256s (`v6.1`, All Prior Tarballs Preserved on Disk per Rule 9)**:
    - `Job 12` `1.2B` (`gd_a2 + sac_full + A6 v6.1`) smoke + host `ABBA`: `/workspace/a6_sr39_1_2b_gda2_sacfull_smoke_v6_1.tar.gz` (`0.197 MiB`, `sha256=fcfb3d6b858420eddb2eb20f3076b0ed94eb0b5e8f7f5ac95468aefdb8503208`)
    - Clean Rule-15 prod drop-in `v6.1` (`sr-39/a6-merged-prod/`): `/workspace/a6_merged_prod_v6_1.tar.gz` (`0.141 MiB`, `sha256=ea651e961e826f38acfef174b0b51613511bad3dbe0e6cdae8cd62f22a1a410a`)
    - Completed `Job 11` (`v6`): `/workspace/a6_sr39_abc_parity200_v6.tar.gz` (`0.165 MiB`, `sha256=385de1dd502ed2b3f9f23dca8c9621afa3c8b9adc8b7cadae8f0b2922b9a1543`)

- **Next Steps**:
  1. Pre-pack `Job 13` (`/workspace/a6_sr39_1_2b_gda2_sacfull_parity200_v6_1.tar.gz`, 200-step `1.2B` `gd_a2 + sac_full + A6 v6.1` parity + full Dev scoring) immediately while `Job 12` runs (Rule 3).
  2. Post the complete `Job 11` 4-shape readout + `v6.1` host-port update on `#2562dc0`, and poll `sandboxctl status 12` + `/shared/alerts/sr-39.md` at >= 5 min intervals (Rule 8).
