# sr-27 / exp13-b15m-sub10-k1-dualsurf-air-extra7 (`[B][15m-sub10]`, `<= 900 s`)

Pure-static (`test_time_adaptation=false`, zero test-time or cache add-ons, strict train-only isolation) Group B 15-minute `sub10` (`<= 900 s`) synthesis building on `sr-27/exp11-b15m-sub10-extra-curated@283a4132` (`nanotb/288`, `0.198360`), `sr-19/exp07a-b15m-sub10-16l-rnpm-goldentile@b0851065` (`nanotb/296`, `0.182935`), `sr-26/exp04-dualsurf-roweq-static-900s@b29b98d9`, and `sr-18` (`#f3e7c08`):

1. **Single-Trunk Capacity-Matched 352.44M `16L x 1024D x 3072FFN` U-GAU+MLP (`K=1`, `lr_mult=0.95`, `target_train_wall=802.0 s`)**:
   - Confirmed inside `nanotb/288` (`16L x 1024D` beat `24L x 1024D` by `-0.00712` BPB in `-24.2 s` at equal ~`320 s` budget); allocating the full `~745 s` single-trunk budget reaches `~0.75 B` tokens with `~37 s` scoring (`~839 s <= 900 s`).
2. **Exact Disjoint Golden-Phase Partition Tiling (`--golden_part_tile 1 --ctx_warmup 8192`)**:
   - Replaces `1-win` session truncation (`ctx_warmup=128`) with `100%` exact `1x` session coverage (`0` target overlap within an epoch, `>= 8,192` tokens of real preceding session context on every continuation tile, and Golden-ratio QMC boundary rotation across epochs).
3. **7-Pool Curated `/data/train/extra/` (`--extra_curated 2`) + `AIR`-Aligned Pure-Primary Stage-3 Cooldown (`[0.68, 1.00]`)**:
   - 7 parallel background workers stream up to `600 M` repo-disjoint tokens across Tier-0 (`b4`, `b3`, `b1` native `/data/train` twins) and Tier-1 (`ExtraANorm(a)` + `submit`-safe `OpenHandsNorm(c8, c12, c11)`), mounting at `stage1_end = 0.14` (`s2 = (0.22, 0.48, 0.30)`) and switching cleanly to `(1.00, 0.00, 0.00)` at `stage2_end = 0.68` so `95.3%` of `Power-EMA (gamma=6.94)` weight sits strictly inside `100%` primary `/data/train`.
4. **Area-Matched `AIR` LR Decay (`--air_decay 1 --wsd_decay 0.52`, `arXiv:2610.40362`) + Closed-Form `LR-FBall` (`0.88`) + `AdamC` (`wd_emb=0.005, wd_emb_anneal=2`, `arXiv:2506.02285`) + Bilateral `DualSurface` + `RowEq-AdamH (0.15)` + Cached Contiguous `_get_head_t` Eval + `EDM2 Power-EMA (gamma=6.94)` + `T*` Fold**.
