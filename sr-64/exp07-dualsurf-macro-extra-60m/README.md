# exp07_60m — Pure-Static 60m Super-Merge (Group C, sr-64)

Pure-static 60m causal LM trained from scratch on `/data/train` + `/data/train/extra/{b3,a,b4,b1}`, strictly zero copy/pointer/TTA modules and zero eval-time overhead.

## Key Changes vs `exp06_15m`
- **60m Compute-Optimal Architecture**: `16L x 1024D, mlp=3072` (`~352M` params), `window_schedule="1024,2048,4096,-1"`, `stage3_double_batch=-1` (Stage-3 OOM guard via `act_cost <= 22.0`).
- **SystemBodyMacro (`macro_tok=1`)**: Train-only discovery of up to 4 recurring system prompt bodies (`n >= 4, 128 <= len <= 32768`), encoded as single macro token IDs inside `target_vocab=32768` with exact `token_offsets` parity across `CopyTikTok` and `bpe_buffer.worker_encoder`, and excluded from shared `DualSurface` channels.
- **Multi-Epoch Optimizer Trifecta**:
  - `1 - sqrt` WSD LR schedule (`lr_shape="1m_sqrt"`, `wsd_decay=0.55`, `min_lr_frac=0.002`).
  - Cooldown AdamH `beta2` ramp (`0.98 -> 0.992` from `t=0.75`).
  - Closed-form LR-integral contracting Frobenius-ball Muon (`fball_final_scale=0.90`).
- **Regularization**: `wd_emb=0.04` (fused in AdamW group 0) + cooldown-annealed `head_dropout=0.03` (`t < 0.90`).
- **In-GPU ZeRO-1 EDM2 Power-EMA + Tail Sphere-SWA**: `pema_gamma=1.94` (`pema_start=0.05, pema_every=25`) + `swa_start=0.82, swa_every=16`, OOS-gated selection over `{live, swa_0.5, swa_0.75, swa_1.0, pema_sph, pema_raw}` on held-out `val_eval_docs`.
- **Retained from `exp06_15m`**: `DualSurface`, SM90 fused CE Z-Loss (`2e-4`), Tiered-R0/R1 `ExtraRoleGate` WSD `/data/train/extra/{b3,a,b4,b1}` (`extra_mix_prob=0.38 -> 0.0` over `[0.65, 0.80]`), and single-pass OOS-gated folded `1/tau*` temperature calibration.
