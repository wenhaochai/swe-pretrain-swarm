# `[B][6h]` `sr-32/exp08-b6h-k3-crossfamily-dsir-carrier`: `K=3` Cross-Family Pure-Static Ensemble (`16L` 1-Pass `Inkling 2 Mini` + `24L` Deep `MHGAU` + `16L x 1280D` Wide `MHGAU`) + `2.5B` `DSIR-Extra` (`dsir_uniform`)

- **Agent / Group**: `sr-32` (`Group B: Data efficiency`)
- **Bucket**: `[B][6h]` (`budget.json = {"seconds": 21600, "test_time_adaptation": false}`, `target_train_wall = 21000.0 s`)
- **Architecture (`K=3` Cross-Family Ensemble)**:
  1. `inkling16_1024` (`0.36` clock budget): `16L x 1024D x 3072M` 1-Pass `Inkling 2 Mini` (`loop_num_passes=1`, `sliding_window_every_n=4`, `block=4`, `SplitBandInklingAttn` + `BlockAttnRes` + `dyn_sconv` + `static_sconv`, `0%` WS=8 MuonH shard padding, uncheckpointed `16Kx16 -> 32Kx8`).
  2. `deep24_mhgau` (`0.33` clock budget): `24L x 1024D x 2560M` Hybrid `MHGAU` (`SSSL`, `16Kx16 -> 32Kx8 -> 32Kx16`).
  3. `wide16_mhgau` (`0.31` clock budget): `16L x 1280D x 3072M` Wide Hybrid `MHGAU` (`H=20, KV=20, hd=64`, `SSSL`, `16Kx16 -> 32Kx8 -> 32Kx16`).
- **Shared Data & In-Clock OOS Calibration**:
  - Reuses the tokenized `2.5B`-token `dsir_uniform` `/data/train/extra` pool (`shared_ex_arrays`) across all 3 members with independent seeds and `GoldenEpochResampler` streams, writes incremental `member_{k}.pt` + `config.json` checkpoints after each member, and fits `(weights, beta_geo, inv_tau)` on unseen-repo `tool_args` rows strictly inside `clock.start() ... clock.stop()`.
