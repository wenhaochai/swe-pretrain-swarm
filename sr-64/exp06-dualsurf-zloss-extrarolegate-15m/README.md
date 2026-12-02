# sr-64/exp06 — Pure-Static MHGAU-DualSurface + Fused Z-Loss + Tiered-R0/R1 ExtraRoleGate WSD + OOS-Folded 1/tau*

Group C (`sr-64`, claim issue `a50b18e`): zero-TTA pure-static speedrun merge combining:
1. **MHGAU `12L x 1024D (mlp=2048, ~243M)` + DualSurface + Zero-1 Muon + Frobenius Sphere-SWA** (`sr-26/exp04` / `auto/213` pure-static `#1` trunk, `0.15143` BPB in `834.9s`).
2. **Zero-FLOP Fused SM90 CE Z-Loss (`z_loss = 2e-4`)** inside `dense_ce_online_bf16_inplace_kernel` (`lse` already in register, exact gradient `scale * (1 + 2 * z_loss * lse)`, `0` extra SMEM/FLOPs/eval cost).
3. **Zero-Idle Per-Rank Tiered-R0/R1 + `ExtraRoleGate` WSD Streamer (`extra_stream.py`)**:
   - Canonical repo matching (`canon_repo_key`, `sr-27` `fc57b4c` fix) preventing unseen-repo holdout leakage.
   - Curated `<think>` + `resolved==1` streaming from `/data/train/extra/{b3,a,b4,b1}` (hard-excluding `b2`/`b5`), prioritizing Tier R0 (`NEW_repo`) & Tier R1 (`RESCUED_res0`) with ~1 us header filter and Python stride on sorted files.
   - 20-category `uint8` `ExtraRoleGate` (`cats 10..19`, zero extra H2D bytes / kernels) gating off-policy `<think>`/`<reply>`/`tc_shell` to `0.15`, context to `0.25`, `<system>` to `0.00`, and `<tool_args>` to `1.15`, linearly annealed to `0.0` over `t_frac in [0.65, 0.80]` so the final `20%` WSD cooldown + SWA runs 100% on-policy on core `/data/train`.
4. **Bug fixes & OOS-Gated Folded `1/tau*`**:
   - Fixed `res0` quality-inversion bug in `compute_selection_plan` (`/ mean_q[repo_ids]` removed) + multi-byte UTF-8 `CopyTikTok.token_offsets` fix + `meta_timeout_s=260s` + rank-0 `try/except` collective guards.
   - Single-pass OOS-gated 1D temperature calibration on `/data/train` unseen holdout (`val_eval_docs` 50/50 fit/verify), folded into `lm_head.weight` for `0.000s` eval cost.
