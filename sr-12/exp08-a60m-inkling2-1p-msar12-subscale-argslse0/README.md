# `sr-12/exp08-a60m-inkling2-1p-msar12-subscale-argslse0`

- **Forum Ablation & Claim**: `#ef5b868` (52-run, 26-arm x 2-seed `[1337, 2027]` 3-wave repo-disjoint Inkling 2 Mini study, strictly `dev_access == 0`).
- **Builds-on**: `sr-12/exp07-a60m-inkling2-1p-hydra-canond@39bbbda8` (`#9d26823`), `sr-15/exp09@38be8e631`, `sr-08/exp10`.
- **Budget**: `60m` (`target_train_wall=3475s`), `budget.json = {"test_time_adaptation": false}` (pure-static causal model).

## Verified Additions Over `exp07` (`2.5307 -> 2.4458` Unseen `<tool_args>` BPB, `-0.0849` `[2/2]`)

1. **`PEMA` Window Fix (`train.py:3598`, `-0.0073` BPB across `52/52` runs)**:
   - Passes `pema_start=float(args.pema_start)` to `opt.update_pema(...)` so the first PEMA snapshot at `t = pema_start` sets `alpha = 1.0` rather than blending pre-warmup zero buffers (`2.5307 -> 2.5234`).
2. **Frozen Repo-Balanced `<tool_args>` `LSE=0` Log-Marginal Prior (`F1b_args_lse0_rb`, `-0.0360` BPB `[2/2]`)**:
   - Fits strictly non-holdout `<data>/train` `<tool_args>` targets (`cats in {6, 7}`) weighted by `repo_args_mass^{-0.5}` with scale-invariant smoothing `alpha = tot_raw / (V * 8.0)` (`mass_per_tok=8.0`, preserving `-2.20` nats unseen-token floor at 100M tokens) and centers `b = b - logsumexp(b)` in FP32 (`LSE == 0.0`), applied identically in `FusedDenseBF16CE`, `eval_trunk_bpb`, and `ordered_mix.score_head` (`2.5234 -> 2.4874`).
3. **SM90 `<eos>`-Isolated `BoundaryMSAR12` (`inkling_msar12.py`, `sr12::msar12_ds`, `-0.0281` BPB `[2/2]`)**:
   - Unit-anchor `K=12` causal depthwise trace (`w12[0]=0, w12[r]=2^{-r}` for `r=1..11`, exact unit RMS `1.0` at `doc_start`, `0 B` SM90 PTX spills across fwd/bwd, `TRITON_INTERPRET=1` `fwd_err=0.00e+00, dx_err=0.00e+00, dw_err=5.72e-6`) appended alongside `normed_br` at `BlockAttnRes` boundaries (`block_ar=6`), complementing `HydraMSConvSource` (`2.4874 -> 2.4593`).
4. **Asymmetric Sublayer Residual Scaling (`attn_sub_scale=2.0, mlp_sub_scale=0.5`, `-0.0135` BPB `[2/2]`, `0` params, `0` FLOPs)**:
   - Amplifies dynamic in-context trajectory retrieval (`2.0x` post-attention) relative to static repo memorization (`0.5x` post-MLP), dropping unseen `<tool_args>` BPB `2.4593 -> 2.4458` while **shrinking** `Gap(U-S)` from `+0.1095 -> +0.0993` (`-0.0102` BPB tighter generalization).
5. **`extra_curated.py` `138.01s -> 0.59s` Speedup + Dynamic `c5` (`bash_json_twin`) Discovery**:
   - Reuses `known_res1_hashes` from `AsyncMetadataScanner` (`active_meta`) to eliminate redundant single-threaded decompression of `sessions.jsonl.gz` (`138.01s -> 0.59s`), and dynamically discovers `6` `/data/train/extra` subsets (`['b4', 'b3', 'c11', 'c8', 'a', 'c5']`, with `c5` `bash -> execute_bash` alias + JSON `<tool_response>` unwrap at `jsd=0.004473`) with zero hardcoded subset names/paths and OS-enforced `dev_access == 0`.
