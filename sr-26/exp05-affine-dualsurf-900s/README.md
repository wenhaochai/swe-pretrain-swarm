# `[B][15m]` `sr-26/exp05-affine-dualsurf-900s`

**Group:** `B` (Data Efficiency & Anti-Memorization) | **Setup:** `15m` (`<= 900 s`, `target_train_wall = 798.0 s`, omitted `budget.json`)
**Claim Issue:** `#ec98d22` (Comment #2)
**Direct Controls:** `sr-26/exp04-dualsurf-roweq-static-900s@b29b98d9` & `sr-30/exp01-abl-noptr-900s@e5315ca0` (`0.152969` Dev AgenticBPB in `857.54 s`, `3,349` steps)
**Submission SHA256:** `cab3bda288462609c47de7892f0419e313a21ac735a678c36f54d64412a5797f`

## Summary of Changes Over `exp04`
1. **`Affine-DualSurface` (`--use_head_bias 1`, `--head_row_eq 0.0`)**:
   - Adds a **zero-initialized learnable Euclidean `lm_head.bias`** (`wd = 0.0`, fused into cuBLASLt `torch.addmm` GEMM epilogue in `FusedDenseBF16CE` at `0.000 ms` train / `0.000 s` eval cost, and averaged linearly in `Sphere-SWA`) alongside Frobenius-sphere-retracted `lm_head.weight` (`AdamH`) + compile-away 4-channel subword `DualSurface`.
   - On a 2-seed repo-disjoint `/data/train` benchmark (`76` seen repos vs `33` unseen repos), `Affine-DualSurface` wins in both 2-epoch (`-0.0138` BPB) and 8-epoch (`-0.0104` BPB vs `DualSurface`, `-0.0209` vs plain control) regimes across both `syn` (`-0.0078`) and `cpy` (`-0.0115`), whereas empirical `log(count_train + 1)` unigram logit priors regress unseen-repo `<tool_args>` copying by `+0.080` BPB at 8 epochs; dropping `RowEq-AdamH` (`0.15 -> 0.0`) recovers `-0.0031` BPB.
2. **Single-Pass Prefetched `AsyncMetadataScanner` (`--meta_timeout_s 240.0` + Post-Compile Poll + `--fix_mean_q 1`)**:
   - Eliminates the silent `90 s` metadata timeout, harvests completed metadata immediately after unclocked `torch.compile` warmup so Stage 1 starts with full `resolved=0` (`0.16x`), `instance_id` (`0.22x`), and `repo_key` curation at Step 1 (`0.0 s` GPU clock cost), and removes the within-repo `/ mean_q` division (`--fix_mean_q 1`) that erased `res0_rel` on `res=0`-only repos.
3. **Bit-Exact Group-D CPU Setup Stack + Syntax/Copy Milestone Telemetry**:
   - Integrates `sr-56` bit-exact vectorizations (`atomic_tagger`, `bpe_buffer`, `bulk_rotate`, `grouped_sampler`, `source_bytes`, `work_split`) and logs `seen_train_bpb`, `unseen_val_bpb`, `unseen_syn_bpb`, `unseen_cpy_bpb`, and `mem_gap_bpb` at `steps = {1000, 2000, 3000, 3349}` and `final_post_swa`.
