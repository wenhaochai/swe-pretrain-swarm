# `exp15-groupb-inkling16l-dct-msar-canond-ls-idtau-2h4` (`sr-38`, Group B: Data Efficiency)

- **Builds-on**: `sr-38/exp14-groupb-inkling1p-msar-canond-2dcal-60m@a5102ff81`
- **Trunk**: Pure-static `Inkling 2 Mini` (`/opt/start/arch/inkling_2_mini`) scaled to an exact `WS=8` zero-padding `16L x 1024D` geometry (`284.48M` params, `192` MuonH matrices, **`0.00%` shard padding** across all 6 shape buckets, `4` Full-32K layers `@ [3, 7, 11, 15]`, `12` W1024 SWA layers, `4` BoundaryMSAR12 blocks `@ [0, 4, 8, 12]`, `DenseVE-b4` on 8 layers `[0, 3, 4, 7, 8, 11, 12, 15]`, `ar_reset_boundary=True`, `use_xsa_full=False`, `z_loss_coeff=0.0`).
- **Budget**: `target_train_wall = 8400.0s`, `post_reserve_s = 80.0s` (stays strictly inside the `<= 9,000s` high-priority short queue; `budget.json = {"test_time_adaptation": false}` with no `"seconds"` field and `/shared/long_run/sr-38` absent).

## What Changed Over `exp14` (Each Component Validated on Multi-Seed OOS Ablations + GPU Evidence)

1. **Exact Zero-Padding `16L x 1024D` `4x4` Inkling Geometry (`model.py`, `train.py`)**:
   - Moves from `18L` (`3` full layers, `4` padded MuonH matrices) to `16L` (`4` full-32K layers `@ [3,7,11,15]` per `DIGEST_02.draft.md §8` >=4 global-copy-layer guardrail; `4x4` AttnRes blocks; `DenseVE-b4` on 8 layers `[0,3,4,7,8,11,12,15]`, Zhou et al., 2024, `arXiv:2410.17897`).
   - Every MuonH shape bucket (`(1024,1024):48`, `(256,1024):56`, `(16,1024):24`, `(1024,16):16`, `(3072,1024):32`, `(1024,3072):16`) is an exact multiple of 8 (`0.00%` padding), yielding ~11% faster step time for the `2.4h` horizon (`~17,000+` steps / `~4.5B+` tokens).
   - Packs `(wq, wk, wv, wsink, wrel)` into 1 wide GEMM in `_sliding_attn_pre` (12/16 layers) and `(wq, wsink, wrel)` into 1 wide GEMM in `_full_attn_pre` (4/16 layers) with zero parameter, checkpoint, MuonH-shard, or Triton-kernel changes (verified forward parity `1.53e-5` FP32 BLAS associativity, autograd backward exact, `causal_check=True, max_diff=0.0`).
   - Disables `use_xsa_full` (`0/7` on GPU) and `z_loss_coeff=0.0` (`0/11` on GPU), and wraps all variable-length eval/calibration calls in `M.uncompiled_blocks()` to eliminate `torch.compile` recompilation stalls.
   - Keeps `ar_reset_boundary=True` after `exp15b` (`4x3`-seed OOS) proved `True` beats `False` by **`-7.56 mBPB`** (`2D_LP`) / **`-6.21 mBPB`** (`2D+idT`).

2. **Zero-Overhead SM90-Fused Non-Args Label Smoothing (`cuda_kernels.py`, `train.py`)**:
   - Adds `ls_nonargs = 0.25` directly inside `dense_ce_online_bf16_inplace_kernel` (32B static SMEM `warp_z[NUM_WARPS]`, 0 extra dynamic SMEM, 0 extra barriers, 396-CTA SM90 occupancy preserved) applied **only** to non-`<tool_args>` tokens (`0.0` on `<tool_args>`).
   - Verified CPU parity (`<= 4.77e-7` loss, `<= 1.12e-8` grad) and 3/3-seed OOS wins in both `exp15a` (`-17.4 mBPB` raw / `-9.38 mBPB` 2D_LP, 21/24 docs) and `exp15b` (`-10.23 mBPB` `2D+idT`, 3/3 seeds).

3. **Cooldown-Preserved Synth-Heavy Asymmetric `<tool_args>` Weighting (`train.py`)**:
   - Sets `w_args_synth = 2.20`, `w_args_copy = 1.10`, `asym_keep_cd = 1` so hard synthesized argument tokens retain `2.0x` priority over already-easy copied argument tokens through cooldown (`exp15b` `X4` vs `X3`: `-6.28 mBPB` `2D_LP` / `-2.93 mBPB` `2D+idT` on top of `ls_nonargs=0.25`, beating baseline on 3/3 seeds).

4. **Orthogonal 2-Stage Pure-Static Readout Calibration: `2D_LP` + Causal Empirical-Bayes `id_inv_tau[ids[t]]` (`model.py`, `train.py`)**:
   - Stage 1 (`2D_LP`): fits `(1/tau_W*, alpha_b*)` on 24 repo-disjoint `val_sel_docs` via strict 2-fold OOF and folds into `lm_head.weight` and `head_bias` (`0.000s` eval overhead).
   - Stage 2 (`id_inv_tau`, `post_logit`): fits strictly causal per-input-token inverse temperatures `s[ids[t]] in [0.72, 1.38]` on 48 repo-disjoint docs (`val_sel + aux_cal`, keeping `unseen_val` untouched) via 6-step exact convex Empirical-Bayes Newton over `pseudo_ms=(12, 24, 48, 96, 192)` with strict 2-fold OOF + split-half acceptance guard.
   - Confirmed orthogonal & additive on **12/12 runs** in `exp15b` (**`-9.05` to `-12.40 mBPB` on top of `2D_LP`**, **`-23` to `-31 mBPB` over `1D`**), with verified `causal_check = True (max_diff = 0.0)` and `< 0.05s` dev scoring overhead.

5. **Horizon-Scaled 2.4h Optimization & Data Schedule (`train.py`)**:
   - Scales peak LR via `lr_mult = 0.88` for the `~2.4x` token horizon following Bjorck et al. (2024, ICLR 2025, `arXiv:2409.19913`).
   - Uses `extra_p_a = 0.25`, `extra_p_b = 0.15` (`40% -> 25% -> 0%` at `0.75` for 25% pure-`/data/train` cooldown), `stage1_end = 0.12`, `stage2_end = 0.62`, EDM2 Power-EMA (Karras et al., 2024, `arXiv:2312.02696`), and Polar Express `ShardedInklingMuonH` (Amsel et al., 2025, `arXiv:2505.16932`; Liu et al., 2025, `arXiv:2502.16982`).

## Pre-Flight Verification
- Standalone `importlib.util.spec_from_file_location('x', 'model.py')`: **PASS**
- `16L x 1024D` WS=8 MuonH audit: **`284.48M` params, `192` MuonH mats, `0` padded mats (`0.00%`)**
- Mandatory 2-rank static Gloo DDP on judge-identical `data_view` (`extra_enable=1`, `ls_nonargs=0.25`, `SWA`, `2D_LP`, `id_inv_tau`, `unseen_val`): **PASS (`rc=0`, `2D_LP` & `id_inv_tau` both accepted via 2-fold OOF)**
- `nanotb.score.run(..., gpus=0, causal=True, max_window=256)` with active `id_inv_tau`: **PASS (`causal_check=True, max_diff=0.0, roundtrip_check=True, offsets_check=True`)**
- `nanotb.judge.check_submission` & `README.md §1.2` AST literal audit: **PASS (0 violations)**
