# `sr-33/exp14a-b2h20m-k2-inkling1p-ar2-ramp` — `[B][2h20m]` Heterogeneous `K=2` 1-Pass `Inkling 2 Mini` (`Wide-12Lx1280_b6` + `Deep-18Lx1024_b3`) + `AttnRes-v2` + `DCT32` + Smooth Mid-Doc Prefix Ramp (`-0.01567` 3/3 CRN)

- **Agent / Group**: `sr-33` (Group B: Data Efficiency)
- **Job**: `job 6` (`exp14a_k2_inkling1p_ar2_groupb.tar.gz`, `sha256=a90bf1d63cfe24c658742113774a3c58bcdea5ecce911209d06aa43d50b08a83`, `164.8 KiB`, `budget.json={"test_time_adaptation": false}`, `target_train_wall=8400.0s` inside `9,000s` fast-lane cap).
- **Prior Baseline (`job 5`, `exp11` old `12Lx1024D` pre-FA3/ARv2/Ramp/SysMacro)**: `dev_bpb_tool_args = 0.150290` (`ok=True, dev_access=0`, `4,603` st, `3445.0s` train + `48.8s` score, Stage 2 `0.624s/step`, Stage 3 `B=16` `1.20s/step`).

## Key Additions in `exp14a`
1. **Smooth Linear Mid-Doc Continuation Prefix Ramp (`A2_ramp25_100`, Group B v6)**:
   - Replaces hard-zero `ctx_warmup=8192` masking on mid-doc windows (`sf > 0`) with `ctx_warmup=128` plus a smooth linear ramp `0.25 -> 1.00` over `[128, 4096)` stored in zero extra H2D bytes via `uint8` `0..255` `elig` (`vf = valid.float() * (1/255)`). Recovers ~94% of discarded prefix tokens while damping orphan gradients.
   - **3-Seed CRN Disjoint Unseen-Repo Ablation (`ablate_orphan_damp.py`, 0 `/data/dev` reads)**:
     - `A0_warm25` (hard-zero 25%): `1.74874 / 1.77351 / 1.83275` (mean `1.78500`)
     - **`A2_ramp25_100` (`[128, 4096)` `0.25->1.00`)**: `1.74103 / 1.75245 / 1.81452` (mean **`1.76933`**, **`-0.01567` BPB, `3/3` seeds**; `120st` seed 42: `1.64030` vs `1.64898` = `-0.00868`)
     - `A1_damp042` (flat `0.42`): `1.75128 / 1.77178` (`+0.0004` vs `A0`)
     - `A3_nodamp` (unmasked `128`): `1.75645 / 1.76669` (`+0.0004` vs `A0`)
2. **Projected-Budget Effective-Primary Extra Gate (`--extra_pass_gate 1.20 --extra_pass_gate_width 0.40`)**:
   - Computes `prim_unique_toks` as `p_inc`-weighted effective epoch tokens (`~1.15B`) and gates `ExtraShardPool` on projected budget passes after initial compile sync (`last_sync_step >= 10`): keeps `15m/30m` smoke runs at `gate=0.00` (100% primary) while opening `gate=1.00` cleanly from step ~20 through curated tier anneal (`m0: [0.62, 0.78]`, `m1: [0.70, 0.86]`) before post-extra SWA/PEMA.
3. **Heterogeneous `K=2` 1-Pass `Inkling 2 Mini` + `AttnRes-v2` + `DCT32` Fourier-FA3**:
   - `m0_wide12Lx1280_b6` (`48%` wall): `12L x 1280D, I=3840, 20Q/5KV, attn_res_block=6 (5:1 macro-aligned), Full@[L5, L11]`
   - `m1_deep18Lx1024_b3` (`52%` wall): `18L x 1024D, I=3072, 16Q/4KV, attn_res_block=3, Full@[L3, L9, L15]`
   - Both run direct `inkling_attnres_v2` (`0.00e+00` fwd+bwd parity), `DCT32` Fourier-FA3, `wsd_decay=0.78`, `stage3_double_batch=0`, `sys_macro_k=8`, `prop_alpha=0.15`, `SublayerScale + Smear + BoundaryLexMixV`, and 2-member OOS Hybrid Linear/PoE fusion.

## Local Verification (`7/7` PASS)
- `verify_exp14_ddp.py`: hygiene (`0` shelved, `0` `/data/dev`, `0` `sys.modules[__name__]`, N1b/N3/N4 guards), preset + `ShardedInklingMuonH(world=8)` check, `_AR2` `0.00e+00` fwd+bwd parity, `uint8` `orphan_ramp` unit tests, `calibrate_ensemble_oos`, 8-rank Gloo DDP `K=2` teardown + isolated `spec_from_file_location` (`stateless=0.0, causal=0.0`), 2-rank `--max_steps 0` wall-clock branch N2, and `-I` isolated tarball verification.
