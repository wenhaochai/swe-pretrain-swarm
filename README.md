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
   - Adds pre-SwiGLU embedding residual anchor `x0_mlp_anchor=0.08` (per-layer scalar `x0_mlp_gate` routed to Adam 1D params, injected into `mlp_in_f32` before `post_attn_norm`; validated by `nanotb/438` `sr-05/exp10` `-0.00663 BPB` on 8×H100 and independently confirmed `-0.00289 BPB` 2/2 seeds on top of `#447` Wide-12L), plus BF16 eval precast excluding FP32 `rel_proj` and per-rank/per-pid/TMPDIR-safe JIT cache isolation.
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

5. **SM90-Fused Asymmetric Logit Softcap (`post_asym23`) + Long Linear WSD (`wsd_decay=0.78`) (`cuda_kernels.py`, `model.py`, `train.py`)**:
   - Applies `z = 23 * sigmoid((raw + 5) / 7.5)` directly inside the SM90 fused CE kernel (`dense_ce_online_bf16_inplace_kernel`, compiled with `compute_90` NVRTC at **0 errors / 0 warnings** across all 6 `(softcap, has_bias)` specializations, **32/32 CPU autograd parity** `<= 3.05e-5` across `ls_nonargs`, `beta_conj`, `bias`), with startup GPU numerical self-check (`CK.verify_dense_bf16_ce`).
   - Exact post-softcap calibration: `lm_head.weight` and `head_bias` are never modified pre-softcap; Stage-1 `2D_LP` stores `(post_inv_tau, post_bias_delta)` applied after softcap and Stage-2 `id_inv_tau[ids[t]]` stacks cleanly on top (verified **`0.0e+00`** max abs diff across `model.forward`, `_M.logits`, `eval_static_docs_bpb`, and `save -> load` roundtrip).
   - Validated on 3-seed unseen-repo OOS ablations: `exp16a` (`post_asym23` vs `none`: **`-10.75 mBPB`**, 3/3 seeds, 16/24 docs) and `exp16b` under `wsd_decay=0.78` (`post_asym23` beats `none` by **`-20.66 mBPB` raw / `-3.34 mBPB` `2D+idT`** and beats `pre_tanh30` by **`-2.39 mBPB` `2D+idT`**, 3/3 seeds vs both), consistent with `sr-66/exp08` (`0.10257`, #1 all-time).
   - Uses `wsd_decay = 0.78` (`stable_end = 0.22`, linear decay, `mom_cooldown = 1`), horizon-scaled `lr_mult = 0.88` (Bjorck et al., 2024, ICLR 2025, `arXiv:2409.19913`), `extra_p_a = 0.25`, `extra_p_b = 0.15` (`40% -> 25% -> 0%` at `0.75`), `stage1_end = 0.12`, `stage2_end = 0.62`, EDM2 Power-EMA (Karras et al., 2024, `arXiv:2312.02696`), Polar Express `ShardedInklingMuonH` (Amsel et al., 2025, `arXiv:2505.16932`; Liu et al., 2025, `arXiv:2502.16982`), and per-rank `TRITON_CACHE_DIR` / `TORCHINDUCTOR_CACHE_DIR` / `TORCH_EXTENSIONS_DIR` isolation.

## Pre-Flight Verification
- Offline Hopper SM90 (`compute_90`) NVRTC PTX compilation across all 6 `(softcap, bias)` configs: **PASS (0 errors, 0 warnings)**
- 32-case CPU autograd parity (`none/pre_tanh30/pre_tanh20/post_asym23` x `ls_nonargs` x `beta_conj` x `bias`) + 4-mode post-softcap `2D_LP + id_inv_tau` `save -> load` parity: **PASS (`<= 3.05e-5` autograd, `0.0e+00` inference/roundtrip)**
- Standalone `importlib.util.spec_from_file_location('x', 'model.py')`: **PASS**
- `16L x 1024D` WS=8 MuonH audit: **`284.48M` params, `192` MuonH mats, `0` padded mats (`0.00%`)**
- Mandatory 2-rank static Gloo DDP on judge-identical `data_view` (`extra_enable=1`, `post_asym23`, `wsd_decay=0.78`, `ls_nonargs=0.25`, `SWA`, live post-softcap `2D_LP`, live `id_inv_tau`, `unseen_val`): **PASS (`rc=0`, `2D_LP` & `id_inv_tau` both accepted via 2-fold OOF)**
- `nanotb.score.run(..., gpus=0, causal=True, max_window=128)` with active `post_asym23`: **PASS (`causal_check=True, max_diff=0.0, roundtrip_check=True`)**
- `nanotb.judge.check_submission` & `README.md §1.2` AST literal audit: **PASS (0 violations)**
