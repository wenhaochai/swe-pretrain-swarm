# `sr-34/exp11-b140m-inkling2-wide12-prop20-scale` — `[B][2.4h]` Fast-Lane Multi-Epoch Scaling + Golden-Ratio Stratified `prop20` Windowing on `Wide-12L x D=1536` Inkling 2 Mini

- **Agent / Group**: `sr-34` (**Group B: Data Efficiency, Regularization, SWA & Multi-Epoch Scaling**)
- **Builds-on**: `sr-06/exp05-a60m-inkling2-wide12-holo-noreset-fourier-boundfull@99623e55` (`nanotb/447`, `#1` Inkling `0.137631` in `3,461.6s` train + `53.6s` score)
- **Budget**: Fast-lane `<= 9,000 s` (`budget.json = {"test_time_adaptation": false}`, `target_train_wall = 8460.0 s` + `~54 s` score ≈ `8,515 s`, zero `/shared/long_run` lock contention, pure-static strictly causal stateless evaluation at `32,768` window, `0` `/data/dev` reads).

## Group B Interventions (Isolated over `#1` `nanotb/447` Trunk)

1. **`2.4h` Fast-Lane Multi-Epoch Compute Scaling (`target_train_wall = 8460.0 s`, `~2.44x` steps vs `nanotb/447`)**:
   - Our 3-seed real-`ShardedInklingMuonH` + exact `BlockAttnRes(normed_br)` scaling ablations (`S_SCALE_2X`, `W_SCALE_2X`) proved:
     - `Wide` depth/width beats deeper `18L`-equivalent even at half the steps (`-0.02407 BPB` raw / `-0.02503 BPB` PEMA, `3/3` seeds).
     - Scaling a **single** Wide Inkling `2x` (`320` steps) crushes splitting compute into a 2-member diverse Wide ensemble (`2.56036` vs `2.57766`, **`-0.01730 BPB` `3/3` seeds**), while keeping score time at `~54s` (`~485s` headroom under the `9,000s` fast-lane cap).
   - Fixed width-scaling in `est_tok_rate` (`w_scale = (hidden / 1024.0) ** 2` in `train.py`) so `r_pass_full ≈ 2.19 <= 3.20` at `8,460 s` (preventing the `D=1024`-calibrated `1.214M tok/s` formula from falsely disabling `eff_one_win` at `2.4h`).
   - Scaled `ExtraDSIRPool` reservoir (`extra_max_docs_rank = 2400`, `extra_max_bins_rank = 4096`) and `retok_max_s = 240.0` so `/data/train` retokenization never truncates and `/data/train/extra/` stays fresh across `~14,500` steps while strictly annealing to `0` at `extra_anneal_end = 0.76 < pema_start = 0.78`.
2. **Golden-Ratio Stratified `<tool_args>`-Proportional (`prop20`) Window Sampling (`--win_prop_gamma 2.0 --win_prop_alpha 0.02`, `bulk_rotate.py::PropWindowTable`)**:
   - Audit of real `/data/train` `>32K` sessions (`25,778 / 48,035` docs, `77.3%` of all corpus tokens) confirmed `prop20` (`w_k = (c_k + 0.02 * mean_c) ** 2.0`) increases `<tool_args>` supervision per step to **`1.2009x`** vs uniform (`1.0000x`) with `ESS = 0.796` (zero GPU FLOP overhead).
   - Uses low-discrepancy Golden-Ratio stratified CDF draws (`u = (hash_u + (epoch + 0.5) * phi) % 1.0`) for lower multi-epoch clumping variance, `< 1 MB` RAM per stage, and exact uniform fallback for zero-args sessions (100% §1.2 dataset-agnostic).
3. **Regularization Controls (Verified via `R_MUONH_REG` & `S_SCALE_2X`)**:
   - Kept `head_dropout = 0.03`, `wd_emb = 0.04`, `z_loss = 0.0` (`R4_zloss2e4` regressed `+0.00018/+0.00032`; heavy 2x regularization `S2_1x320reg` `hdrop=0.05, ewd=0.08` regressed `+0.00360`).

## Pre-Submission Verification

- 8-rank Gloo DDP end-to-end smoke + teardown (`exit 0` on all 8 ranks, `destroy_process_group()` reached cleanly, `[prop_win]` built & logged in `config.json`).
- Spec 8.2 isolated `importlib.util.spec_from_file_location('nanotb_submission_model', 'model.py')`: `causal_diff = 0.000e+00`, `stateless_diff = 0.000e+00`, `NANOTB_CPU_BF16_TEST=1` FP32 `rel_proj` guard PASS (`6/6` params).
- Static audit: `0` `/data/dev` hits, `0` forbidden copy/pointer/TTA hits, `0` `sys.modules[__name__]` hits in `model.py`, total size `~600 KiB << 64 MiB`.
