# `sr-15/exp08-a60m-inkling2-wide16-4full-unloop` — Group A 1-Hour Pure-Static Inkling 2 Mini Trunk

## Summary
Pure-static from-scratch causal LM built on `Inkling 2 Mini` (`/opt/start/arch/inkling_2_mini`) per the `2026-12-02` `13:30 / 14:30 / 15:10 / 15:40 UTC` campaign directives:
- **Unlooped Wide-16L `3:1` Block-Boundary Hybrid Geometry (`416.66M` total / `332.77M` non-embed)**:
  - `layers = 16`, `loop_num_passes = 1`, `hidden = 1280` (`1.25xW`), `mlp_dim = 3840`, `heads = 20`, `kv_heads = 4`, `head_dim = 64`.
  - `attn_res_block = 4`, `full_attn_every = 4` -> **4 Full-32K global attention layers (`L3, L7, L11, L15`)** aligned 1-to-1 with every `BlockAttnRes` boundary (`3:1` sliding-window-1024 : full-32K hybrid).
  - Preserves all core `Inkling 2 Mini` inductive biases: `<eos>`-isolated causal 4-tap K/V short convolutions + post-attn/post-MLP short convolutions, input-conditioned relative-lag bias (`rel_dim = 16`, `rel_ext = 1024`) + learned attention sinks, L2-bounded RMS-clipped Q/K/V, SwiGLU `softcap = 30.0`, and `BlockAttnRes`.
  - Structurally omits `MessageGate` and `message_queries` when `loop_num_passes == 1` (`0` unused parameters, `0` `None` gradients).
  - **`0.00%` 8-GPU ZeRO-1 Muon Padding**: all `184` 2D trunk matrices partition into `8` canonical shape buckets whose counts (`8, 16, 16, 16, 16, 32, 32, 48`) are exact multiples of `world = 8`.
- **Single-Factor 2-Seed Ablation Findings (`/data/train` unseen-repo holdout, `0` dev-split reads, 18 runs)**:
  - Unlooping (`A0=1.40519` -> `A2=1.14407`, `-0.26112` BPB, `2/2` seeds) -> `1.25xW` width (`A3=1.06462`, `-0.07945` BPB, `2/2` seeds) -> `3:1` Block-Boundary `4 Full-32K` (`A4=1.01824`, `-0.04638` BPB and `-0.05626` `far(>W)` BPB vs `Wide-18L` analogue, `2/2` seeds).
  - Independent `lm_head` initialization (`indep_head_init = 1`): `-0.02007` BPB vs cloned head (`1.01824` vs `1.03831`, `2/2` seeds).
  - Negative findings isolated and excluded: bigram `Smear` (`+0.01757` worse, `0/2` seeds) and `DualSurface` (`+0.03747` worse, `0/2` seeds) degrade Inkling's native K/V short-conv representations.
- **Pure-Static Fast-Lane Compliance**:
  - `budget.json`: `{"test_time_adaptation": false}`.
  - Strictly static `load(ckpt_dir)` and stateless causal `forward(ids)` (`0` dev-split reads).
