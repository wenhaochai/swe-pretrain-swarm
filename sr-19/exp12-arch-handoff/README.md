# `[B][60m]` `sr-19/exp12-b60m-inkling12l-d1536-canond-idtau-ramp`

**Group B (`sr-19`, Data efficiency, `60m` `<= 3600 s`) — Unlooped `12L x 1-Pass` `D=1536` `Inkling 2 Mini` (`BoundFull[5,11]` `blk=6` + `Canon-D` Fused SwiGLU `k=4` Depthwise Conv + `All-Layer MSAR` + `Fourier-RelLag` + `ar_reset_boundary=True`) + Group B Data-v4 (`uint8` `[128, 4096)` Smooth Prefix Ramp & Window-Local `7->6` Retagging + `anneal_min=0.06` Pure-Target Cooldown + Distributed 2-Fold Repo-Disjoint Per-Input-Token Temperature `id_inv_tau[x_t]`)**

## Architecture & Parameter Accounting (`loop_num_passes=1`)
- **Canonical Unlooped `1-Pass` `Inkling 2 Mini`** (`12L x 1536D x 4608M`, `H=24, KV=6, hd=64`, `n_layers_per_attn_res_block=6`, `full_attn_every=6`, `full_attn_offset=5`, `budget.json = {"test_time_adaptation": false}`, zero copy/pointer/TTT modules):
  - **2x6-Layer Block Topology (`G2_blk6_off5_none`, `-55.8 mBPB` base / `-47.2 mBPB` `+idtau` across `3/3` seeds vs `blk=3, full_off=3`)**: Block 0 (`0..5`) and Block 1 (`6..11`) each culminate in Global 32K Full Attention (`5` and `11`), and `ar_reset_boundary=True` resets `partial_block` only at layer `6` (immediately *after* Global Full Attention layer `5`), giving final layer `11` direct global 32K retrieval right before `lm_head`.
  - **`Canon-D` Fused Pre-SwiGLU `k=4` Causal Depthwise Conv (`inkling_canond.py`, `--use_canon_d 1`, `--canon_d_lr_scale 3.0`)**: Fused 1-pass Triton fwd/bwd kernel before `(gate_softcap, up_softcap)` SwiGLU (`3/3` seeds).
  - **`All-Layer MSAR` (`--msar_mode all`) + `DenseVE-b3` + `Fourier-RelLag` (`near=64, freqs=32`) + `SublayerScale(2.0, 0.5)`**.

## Group B Data-v4 & Zero-Inference-Cost Calibration (`100%` Runtime `/data/train`-Derived, `§1.2` Compliant)
1. **Zero-Extra-Pinned-Memory `uint8` Smooth Prefix Ramp (`[128, 4096)`, `0.25 -> 1.00`) + Window-Local `7->6` Antecedent Retagging (`--prefix_ramp 1`, `--retag_rot_win 1`)**: Recovers valid rotated-window prefix `<tool_args>` supervision across both primary `/data/train` and `/data/train/extra` while demoting `cat=7` (`args_copy`) -> `cat=6` (`args_synth`) whenever its canonical 2-gram has no antecedent inside the window (`seg_ids[:p]`).
2. **Deeper Pure-Target Context Annealing (`--anneal_min 0.06`)**: Scales late-cooldown context/dead/source weights down proportionally (`0.40x` of `exp11` floors) so `<tool_args>` receives `~90%+` of cooldown gradient mass.
3. **Distributed 2-Fold Repo-Disjoint Per-Input-Token Temperature (`id_inv_tau[x_t]`, `--id_tau_cal 1`, `--id_tau_repo_cap 8.0`, `--val_docs 64`)**: Fits decoupled per-conditioning-token inverse temperatures `s_c in [0.72, 1.38]` via 6 exact distributed FP64 Newton steps with per-repo cap `8.0` and empirical-Bayes shrinkage `m in {6, 12, 24, 48, 96}` on `32` `fit` repos, strictly gated on `32` disjoint `sel` repos (`gain_full >= 2e-4`, `gain_even >= 1e-4`, `gain_odd >= 1e-4`) before refitting `m*` on `fit + sel` (`0.0` causal error, `0.0` stateless error, `0.000 s` eval overhead).

## Controlled Unseen-Repo `/data/train` `<tool_args>` BPB Ablations (Zero `/data/dev` Reads)
- **5-Seed (`42, 1337, 2025, 7, 99`) Data-v4 + Canon-D + `id_inv_tau` Stack (`E4_exp12_stack`)**: **`-0.08971` BPB (`-89.7 mBPB`, `5/5` seed wins)** over `exp11` control (`2.20366 -> 2.11395`).
- **3-Seed (`42, 1337, 2025`) Exact-12L Geometry (`G2_blk6_off5_none` vs `G0_blk3_off3_none`)**: **`-0.05584` BPB (`-55.8 mBPB`, `3/3` seed wins)** pre-`idtau` / **`-0.04719` BPB (`-47.2 mBPB`, `3/3` seed wins)** post-`idtau` (`2.18974 -> 2.14255`).
