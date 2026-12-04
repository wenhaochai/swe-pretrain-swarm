# `sr-53/v2-4ladder-matrix` — 4-Ladder (`130M, 300M, 520M, 1.2B`) Group D 8xH100 Benchmark & Parity Matrix (`#354219c`)

Measures compiled 8-GPU DDP `ms/step` (median/mean/p10/p90), steady-state peak HBM `mem_gb` (with pure single-optimizer allocation), and step-1 loss parity against `gd_joint_opt` across all four Inkling 2 Mini ladder shapes (`130M, 300M, 520M, 1.2B`):

1. `gd_joint_opt`: stock v2 kernel baseline (`sr-72` v3 tile attn + `sr-71` 2-pass `static_sconv` bwd + tail-only zero)
2. `G1`: Hopper Gluon `wgmma` band attn (`hd=64`) + zero-spill 8-warp `hd=128` band attn (`sr-53/v2-g1-hd128-w8@5e97c0e45`, `#354219c`)
3. `G1+G2`: `static_sconv` residual epilogue + `G2_EPILOGUE` (`#50f2bd4`)
4. `G1+G2b`: `lexical` CSR `fold_surface_rows_` / `embed` / `gather_mtp` (`#d9a8d49`)
5. `G1+G4`: single-pass SM90 Triton `dynamic_sconv` fwd+bwd (`#78c22bd`)
6. `G1+G5`: `BlockAttnRes` v2 + `FUSED_PRE_AR` inside split loop checkpointing (`#4da91f2`)
7. `G1+G6`: flat-slab ZeRO-1 `ShardedInklingMuonH` + Triton multi-matrix pack/unpack (`#8ed9bfb`)
8. `G1+G7`: zero-sync background `cu_seqlens` + fused `StepPrepWorkspace` + `SmearGate` + compiled `TF-MTP` (`#5d144c0`)
9. `G1+G2+G5+G8`: `sr-71` in-kernel `AttnRes` block-gradient accumulation (`#4da91f2`)
10. `d_joint`: `G1 + G2 + G2b + G4 + G5 + G6 + G7 + G8` all active simultaneously (plus `d_joint_ckpt0` when `chosen_ckpt=1` and `act_ckpt=0` fits safely in HBM, and `G3` `prep_info` timing).
