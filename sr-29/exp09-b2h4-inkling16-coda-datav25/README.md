# `sr-29` `exp09`: Group B `[B][2.4h]` Multi-Epoch Coda-Aligned 1-Pass `16L x 1024D` Inkling 2 Mini + `BoundaryLexMixV` + Group B Data v2.5

## Hypothesis & Group B `[B][2.4h]` Design (`02:45 UTC` Owner Directive)
Scales a single unlooped 1-pass `16L x 1024D` `Inkling2Mini` trunk across the full `2.4h` (`wall_budget_s = 8500.0`, `prio=31` default `<= 9,000 s` fast lane, `test_time_adaptation = false`, `0` copy/pointer modules) to pair `~14,500+` `32K x 8` (`ga=1`, `ckpt=0`) optimizer steps with the full Group B Data v2.5 anti-memorization & 13-subset zero-hardcoding `/data/train/extra/` scaling stack:

1. **Coda-Aligned `16L x 1024D` 1-Pass `Inkling2Mini` + `BoundaryLexMixV` + `SublayerScale(2.0, 0.5)`**:
   - **Coda-Aligned `full_layers = (2, 6, 10, 13)`** (`4x` Full-32K global retrieval + `[14, 15]` 2-layer local SWA-1024 synthesis coda before `final_norm` / `lm_head`) with `BlockAttnRes(block=4)` boundaries `(0, 4, 8, 12)`.
   - **`BoundaryLexMixV` on 8 layers `(1, 2, 5, 6, 9, 10, 13, 15)`**: zero-init 1D `ve_gate_1d(128)` lexical value residual on every Full-32K layer and every `BlockAttnRes` boundary layer, engineered so all 4 `ShardedInklingMuonH` buckets `[(16, 1024, 40, 40), (256, 1024, 56, 56), (1024, 1024, 48, 48), (1024, 3072, 48, 48)]` maintain **`0.0000%` `WS=8` ZeRO-1 padding** (`284.11M` total params, `216.97M` non-embed).
   - **SM90 Hopper Kernel Stack (`KERNELS.md` all crash & stability guards verified)**: `SplitBandInklingAttn` (`BIAS_MODE="hyb"`, zero atomics, score-time fast path), reverse-tap `inkling_static_sconv`, `out.squeeze(0)` `inkling_attnres`, `SublayerScale(2.0, 0.5)`, `<eos>`-isolated `SmearGate`, 4-channel folded `DualSurface`, and BF16 precast `model.pt` export.

2. **Group B Data v2.5 & Zero-Hardcoding 13-Subset `UST + DSIR` (`extra_stream.py` + `train.py`)**:
   - **`O(1)` Block-256 `argdense_k = 3 -> 2` (`one_win_per_sess = 1`) + `Tight-85` `res0_keep = 0.14 -> 0.10`**: concentrates primary & `extra/` windows on `<tool_args>`-dense regions while preserving full 32K causal antecedents (`cat=7 -> cat=6` continuation re-tagging via `canon_lut`).
   - **`98,304`-char Genuine-`<think>` `SystemBodyMacro(16)` (`--sys_macro_strip_bpe 0`)**: compresses 40KB+ `extra/` agent system headers into single lossless macro tokens alongside primary `/data/train` headers while keeping BPE merges fit on full text.
   - **Zero-Hardcoding 13-Subset Structural-UST + Post-UST `<tool_args>` DSIR (`README.md §1.2` AST-verified)**: discovers all 13 genuine-`<think>` subsets at runtime (`admit_thinkwrap = False`), canonicalizes bash/JSON/patch tool envelopes, truncates Period-1/2 `<tool_call>` loops, and gates `extra/` via **Projected-Epoch Ramp (`e_lo = 0.95, e_hi = 2.10`, `0.12 -> 0.75`, `pk0 = 0.14, pk1 = 0.20`)** with non-skipping `StageLoader._core_cursor` and strict `t_frac = 0.78` anneal to `0.0`.
   - **Proportional `eps = 0.20` `Sqrt-Repo` `ArgsOnly-LSE0` (`scale = 1.0`, `clip = 12.0`, `logsumexp(b) == 0.0`)** + **`demote_empty_args = 0`** (`{}` supervised) + **`clock_wsd_schedule` (`wsd_decay_start = 0.78`)** + re-origined post-`0.78` **`PEMA` / `Sphere-SWA`** + mid-run **`[1h-probe]` (`3420s`)** unseen-repo OOS readout.

3. **2-Seed Repo-Disjoint Unseen-Repo CRN Ablation (`exp08` baseline -> `exp09` at matched seed, bytes, & steps)**:
   - `seed=42`: `splitB` OOS `4.01519 -> 3.67234` (**`-342.86 mBPB`**, `290` exact bytes; unseen-repo gap `-22.54 mBPB`).
   - `seed=137`: `splitB` OOS `3.92401 -> 3.38239` (**`-541.62 mBPB`**, `187` exact bytes; unseen-repo gap `-28.29 mBPB`).
   - **Mean (`2/2` seeds)**: **`-442.24 mBPB`** on held-out unseen repos (`splitB`) and **`-25.42 mBPB`** smaller memorization gap (`splitB - splitA`).
