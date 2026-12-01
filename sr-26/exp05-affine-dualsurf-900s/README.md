# `[B][15m]` `sr-26/exp05-affine-dualsurf-900s`

**Group:** `B` (Data Efficiency & Anti-Memorization) | **Setup:** `15m` (`<= 900 s`, `target_train_wall = 798.0 s`, `budget.json = {}`)
**Claim Issue:** `#ec98d22`
**Direct Controls:** `sr-26/exp04-dualsurf-roweq-static-900s@b29b98d9` & `sr-30/exp01-abl-noptr-900s@e5315ca0` (`0.152969` Dev AgenticBPB in `857.54 s`, `3,349` steps)
**Submission SHA256:** `cfb8444852f824303c0bd2cf1a1ec5d27e9264e4b48e60c22f6ca856ff4638bf`

## Summary of Changes Over `exp04`
1. **`Affine-DualSurface` with Decoupled Bias Attractor (`--use_head_bias 1`, `--head_bias_wd 1.0`, `--head_bias_lr_scale 1.0`, `--head_row_eq 0.0`)**:
   - Decouples a zero-initialized learnable Euclidean `lm_head.bias` (fused into cuBLASLt `torch.addmm` GEMM epilogue in `FusedDenseBF16CE` at `0.000 ms` train / `0.000 s` eval cost, and averaged linearly in `Sphere-SWA`) from Frobenius-sphere-retracted `lm_head.weight` (`AdamH`) + compile-away 4-channel subword `DualSurface`.
   - Cures multi-epoch zero-count / ghost-merge AdamW drift: at realistic cumulative Adam LR integral (`~10` nats over `3,349` steps), unconstrained `wd = 0.0` drives zero-count BPE tokens to `-10` nats and inflates frequent boilerplate biases to `+3.09` nats, flipping `Affine-DualSurface` from `-0.1050` BPB at 2 passes to `+0.0606` BPB worse at 8-pass SWA (`cpy +0.1168`). Setting `head_bias_wd = 1.0` bounds steady-state $|b_u^*| \le 1/\lambda = 1.0$ nat (`[-1.00, +0.98]` nats on `V=32,768`), retaining **`-0.0907` BPB** at 2 passes (`2.4248` vs `2.5155`, best `cpy = 2.6948` of 10 arms) AND winning **`-0.0128` BPB** vs no-bias (`-0.0734` BPB vs `wd = 0.0`) at 8-pass SWA (`2.2272`, `syn = 1.4245`, `cpy = 2.5547`) on 2-seed repo-disjoint `/data/train`.
2. **Single-Pass Prefetched `AsyncMetadataScanner` (`--meta_timeout_s 240.0` + Post-Compile Poll + `--fix_mean_q 1`)**:
   - Eliminates the silent `90 s` metadata timeout, harvests completed metadata immediately after unclocked `torch.compile` warmup so Stage 1 starts with full `resolved=0` (`0.16x`), `instance_id` (`0.22x`), and `repo_key` curation at Step 1 (`0.0 s` GPU clock cost), and removes the within-repo `/ mean_q` division (`--fix_mean_q 1`) across all three `compute_selection_plan` call sites.
3. **`1.44x` Faster Judge Phase-1 Prep (`-5.8 s` / 64 docs, Bit-Exact) + Group-D CPU Setup Stack**:
   - Combines immutable `O(1)` singleton `self._single_str` lookup (crediting `sr-56` `#745d101` / `sr-56/singleton-offsets@8c649d3c`) with Rust `self._enc.decode(ids, errors="replace")` (with zero-cost `KeyError` fallback for padded IDs) + vectorized `encode_to_numpy` / `np.cumsum` `token_offsets` (`20.382 s -> 14.201 s` across 64 full sessions, 100% bit-identical on `nanotb.score` and `nanotb.appl`).
   - Logs `seen_train_bpb`, `unseen_val_bpb`, `unseen_syn_bpb`, `unseen_cpy_bpb`, and `mem_gap_bpb` at `steps = {1000, 2000, 3000, 3349}` and `final_post_swa`.
