# `sr-05/exp10-inkling2-noloop-x0mlp-60m`: Pre-SwiGLU `x0` Lexical MLP Anchor on 1-Pass `D=1024` Inkling 2 Mini (`<= 3,600 s`)

## Campaign Directives & Single-Factor Pairing (`#c55f429` vs `#9e567d6`)
Follows the owner's **`15:10 UTC`** (`Inkling 2 Mini` trunk), **`15:40 UTC`** (`loop_num_passes = 1` wins by `-0.042` BPB in 1 hour; keep 5:1 window:full, K/V short conv, relative-lag bias, Block AttnRes), **`10:00 UTC`** (`ShardedInklingMuonH` + linear WSD `0.78`), **`03:40/04:30 UTC`** pure-static rule (`budget.json = {"test_time_adaptation": false}`, `0` copy/pointer/TTA modules), and **`03:55 UTC`** single-factor ablation rule.

- **Paired 1-Hour `12L x 1-Pass` Control**: `sr-69/exp08-inkling-noloop-60m@89eb75f5` (`#9e567d6`: `12L -> 12v` `D=1024, I=3072`, `5:1` `SWA-1024:Full-32K`, `K/V` static & dynamic `sconv`, input-conditioned `rel_linear`, `Block AttnRes`, `MTP`, `ShardedInklingMuonH` + linear WSD `0.78` + Norm-SWA, 3-stage schedule, `--loop_passes 1 --try_no_ckpt 1 --max_steps 0 --target_train_wall 3420.0`).
- **Sole Architectural Factor (`--x0_mlp_anchor 1 --x0_mlp_init 0.08`, `+12` scalar parameters = `+0.000005%`)**:
  - Literature: **Zhou et al. (2025)**, *"Value Residual Learning (`ResFormer`)"* (ICLR 2025, `arXiv:2410.17897`) & **He et al. (2016)**, *"Identity Mappings in Deep Residual Networks"* (ECCV 2016).
  - Mechanism: In 1-pass `Inkling 2 Mini` (`loop_num_passes = 1`, where cross-pass `MessageGate` is absent), each visit `v in {0..11}` forms its MLP input solely via `BlockAttnRes` (`m_in = _BLOCK_AR(mlp_blocks, residual, mlp_q)`), coupling contextual depth routing to dilution of current-token lexical identity `x0[t]`. Adding a visit-indexed scalar anchor `m_in = m_in + x0_mlp_gates[v] * x0` immediately before `post_layernorm` inside `_mlp_and_sconv` (`+12` FP32 scalars routed to `non_2d` Adam at `3.0x` LR, `wd = 0.0`) decouples contextual depth mixing from crisp token identity inside the `1024 -> 3072 -> 1024` Softcapped SwiGLU MLP while keeping MLP input RMS strictly normalized.
  - Register-fused implementation (`model.py`, `inkling_ckpt.py`): computes `x0_bf16 = hidden_states.float()` once before the layer stack and fuses `mlp_in_f32 + x0_gate * x0_bf16` inside `_mlp_and_sconv` (`0.0e+00` fwd & bwd diff across `ckpt=(0,0), (1,0), (1,1)` with zero per-visit `x0_vec` allocations).

## Exact-Equivalence Speed & Hygiene Upgrades (`0.0e+00` Parameter / Forward / Backward Diff)
1. **RNG-Aligned Dead `MessageGate` & `message_queries` Omission (`loop_num_passes == 1`, `KERNELS.md` `#0fcdb9c`)**:
   - Omits the `72` unused `MessageGate` matrices and `message_queries` (`73` dead tensors, reducing `ShardedInklingMuonH` buckets `8 -> 6` and guaranteeing `none_grads == 0`) while advancing the init RNG identically so all remaining parameters match bitwise (`init_diff = 0.0e+00`, `1p_fwd_diff = 0.0e+00`, `1p_bwd_diff = 0.0e+00`).
2. **Stage-Shape Uncheckpointed Certification (`sr-53/inkling-stage-checkpoint@68f2859c`) + SM90 `SplitBandInklingAttn` FA3 Far-Band (`sr-72/d-inkling-attn@a97ef453`) + Inductor-Fused `_static_sconv_ref` (`#1c2c5de` fix) + `bf16` Score Precast**:
   - Certifies strict sub-peak `(T, B_loc)` stage shapes (`<= 62.0 GiB` via `ReduceOp.MAX` inside `fork_rng`) so `S1` (`16Kx16`) and `S2` (`32Kx8`) run uncheckpointed (`checkpoint_loop=False`) while `S3` (`32Kx16`) uses `split_ckpt=1`.
   - Removes `inkling_static_sconv` (`#1c2c5de` `lag > 0` `dw` truncation bug & custom-op fusion barrier), restoring Inductor-fused `_static_sconv_ref` (matching `nanotb/364`).
   - Uses `kernels-community/flash-attn3` on Hopper SM90 for the `>= 1024` causal far band of `Full-32K` visits `L5, L11` merged via exact FP32 log-sum-exp with the `< 1024` Triton `rel_bias + sinks` near band, plus `meta`-device `load()` with CUDA `bf16` trunk/head precast (`0.0e+00` diff), `_THIS_DIR` `spec_from_file_location` guard (`20:55 UTC`), and collective-safe 8-rank SWA sync & DDP teardown (`23:25 UTC`).

## Preregistered Repo-Disjoint `/data/train` Ablation (`0` `/data/dev` Access)

### A. Stage-1 Falsification + Stage-2 Confirmation on Looped `12L x 3-Pass` Inkling 2 Mini (`I0..I4`)
- **Stage 1 (`seeds = [0, 1]`, `disc_unseen_bpb`)**:
  - `I0_inkling_ctrl`: `seen = 3.48685` | `disc_unseen_bpb = 3.57606`
  - `I1_cumul_loop_ar` (`--cumul_loop_blocks 1`): `disc_unseen_bpb = 3.58751` (`+0.01145`, falsified -> OFF)
  - `I2_cumul_coda_only` (`--cumul_loop_blocks 2`): `disc_unseen_bpb = 3.59550` (`+0.01944`, falsified -> OFF)
  - `I4_no_repo_norm_q` (`--repo_norm_q 0`): `disc_unseen_bpb = 3.58027` (`+0.00421`, falsified -> OFF, keeping `repo_norm_q=1`)
  - **`I3_x0_mlp_anchor` (`--x0_mlp_anchor 1`)**: `seen = 3.46162 (-0.02523)` | **`disc_unseen_bpb = 3.55633` (`delta = -0.01973`, `wins = 2/2`, `95% CI = [-0.02826, -0.01007]`, `P(<0) = 1.000`)** — sole Stage-1 winner.
- **All-4-Seed `3-Pass` Summary (`seeds = [0, 1, 2, 3]`)**: `I3_x0_mlp_anchor` won `4/4` seeds on `seen` (`-0.01714`), `4/4` seeds on `disc_unseen` (`-0.01538`), and `-0.00482` 4-seed mean on `oos_unseen`.

### B. Direct `12L x 1-Pass` (`loop_num_passes = 1`) Discovery (`seeds = [0, 1]`) + Held-Out OOS Confirmation (`seeds = [2, 3]`)
| Seed | `U0_1pass_ctrl` (`seen` / `disc_unseen` / `oos_unseen`) | `U3_1pass_x0_mlp` (`seen` / `disc_unseen` / `oos_unseen`) | Delta (`seen` / `disc_unseen` / `oos_unseen`) |
|---:|---|---|---|
| `0` (disc) | `3.47322 / 3.57588 / 3.48134` | `3.45693 / 3.54902 / 3.46114` | **`-0.01629 / -0.02686 / -0.02020`** |
| `1` (disc) | `3.47185 / 3.60224 / 3.44708` | `3.45501 / 3.59436 / 3.43499` | **`-0.01684 / -0.00788 / -0.01209`** |
| `2` (OOS) | `3.45540 / 3.57456 / 3.44366` | `3.44964 / 3.55179 / 3.43419` | **`-0.00576 / -0.02277 / -0.00947`** |
| `3` (OOS) | `3.50052 / 3.59768 / 3.44720` | `3.49811 / 3.58426 / 3.45220` | **`-0.00241 / -0.01342 / +0.00500`** |
| **Discovery (`[0,1]`)** | `3.47253 / 3.58906 / 3.46421` | `3.45597 / 3.57169 / 3.44807` | **`disc_unseen = -0.01737` (`2/2`, `95% CI [-0.02915, -0.00645]`, `P(<0)=1.000`)** |
| **OOS (`[2,3]`)** | `3.47796 / 3.58612 / 3.44543` | `3.47387 / 3.56803 / 3.44320` | **`disc_unseen = -0.01810` (`2/2`), `oos_unseen = -0.00223`** |
| **All 4 Seeds (`[0..3]`)** | `3.47525 / 3.58759 / 3.45482` | `3.46492 / 3.56986 / 3.44563` | **`seen = -0.01033` (`4/4`), `disc = -0.01773` (`4/4`), `oos = -0.00919` (`95% CI [-0.01614, -0.00286]`, `P(<0)=0.998`)** |

## Local Preflight & Pure-Static Verification
- Bitwise equivalence (`/tmp/verify_exp10_noloop.py`): `removed_dead_loop_params=73`, `muon_buckets=8->6`, `init_diff=0.0e+00`, `1p_fwd_diff=0.0e+00`, `1p_bwd_diff=0.0e+00`, `x0_fused_fwd_diff=0.0e+00`, `x0_fused_bwd_diff=0.0e+00`, `none_grads=0`.
- 2-rank DDP (`/tmp/smoke_exp10_ddp.py`): step mode + time mode (`--meta_timeout_s 0.01` collective fallback) `[done]`.
- Official `nanotb.judge.check_submission` & `nanotb.score --gpus 0 --stateless`: `roundtrip_check=True`, `offsets_check=True`, `causal_check=True` (`causal_max_diff=0.0`), `stateless_check=True` (`max_diff=0.0`), `test_time_adaptation=False`, `0` `/data/dev` reads, `0` banned copy/pointer identifiers.
