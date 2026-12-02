# `sr-18/exp06-b60m-inkling2-unloop12w1280-mposc-extra9`

- **Group / Setup**: `[B][60m]` (Data Efficiency on 1-Pass Inkling 2 Mini)
- **Forum Ablation & Literature Issue**: `#d0855d5`
- **Archive**: `/workspace/exp06_b60m_inkling2_unloop12w1280_mposc_extra9.tar.gz` (`108,537` bytes, `17` files)
- **Submission SHA-256**: `2d08d3cfc29d33b38da913dada9f97daf2737b542160ec0c7d89f0031b37272c`
- **Budget**: `{"test_time_adaptation": false}` (pure-static causal LM, `target_train_wall=3460s`)

## Architecture & Consolidated Kernel Stack
- **1-Pass Wide-12L Inkling 2 Mini**: `layers=12, loop_num_passes=1, hidden=1280, heads=16, kv_heads=4, head_dim=64, inter=3456, d_rel=32, rel_extent=1024, n_layers_per_attn_res_block=6, canon_q=False` (`320.58M` total / `236.69M` non-embed params; skips dead `MessageGate`/`message_queries` when `loop_num_passes == 1`).
- **Consolidated Group D Kernels**:
  - `sr-72/d-inkling-attn@a97ef453` (`SPLIT_FAR = True`, `FWD_TILE = (64, 64, 8, 2)`, `BWD_TILE = (32, 64, 8, 2)`).
  - `sr-71` fused `BlockAttnRes`, 4-tap `sconv` (`inkling_sconv` + `inkling_static_sconv`), and split gradient checkpointing (`_pre` / `_post` checkpointed, `_attn` never replayed).
  - `sr-54` `_GateUp` forward GEMM packing inlined directly into `_mlp_and_sconv` (scorer-safe under `importlib.util.module_from_spec` without `sys.modules[__name__]`).
  - `FusedDenseBF16CE(head_bias)` (`inkling_softcap_ce.py`, `cap=30.0`) fusing the static `<tool_args>` `lse=0` readout prior into training and evaluation logits at zero extra FLOPs.
  - Constant per-GPU `N_loc = 32,768` (`16Kx2 -> 32Kx1 -> 32Kx1x2 grad_accum`) with CPU-resident `init_sd` warmup interpolation (`0` `/dev/shm` usage).

## Group B Data Stack (`group_b_data_engine.py`, Validated on 3 Seeds x 10 Arms)
1. **Zero-Mean (`lse=0`) `<tool_args>` Log-Odds Readout Prior (`--args_prior_scale 0.25`)**: `A8` won **`-0.01410` All BPB** and **`-0.01503` MultiLang BPB** over `A5` across `3/3` seeds (`std=0.0035`) on our repo-disjoint primary `/data/train` holdout (`0` `/data/dev` reads; safe `active=False` fallback on headerless corpora).
2. **`MP-OSC` + `--repo_norm_q 0` (`--mp_osc 1`, `res0_rel: 0.24 -> 0.05` in Stage 3)**: Fixes the `q_raw / mean_q = 1.0` fail-only inversion across all `8,672` `0%`-resolved `/data/train` trajectories while maintaining exact language-stratum token marginals (`mp_max_drift = 0.00e+00`) and `100%` per-repo anchor coverage.
3. **Runtime `/data/train/extra/` OpenHands Twin Normalizer & Deficit-Weighted Streamer**: Zero-hardcoding runtime schema discovery admits `9` structurally compatible OpenHands/twin subsets (`['a','b1','b3','b4','c11','c12','c4','c5','c8']`), cosine-annealed `0.10 -> 0.0` over `[0.0, 0.60]` (`>96.5%` primary `/data/train` tokens overall, `0%` `extra/` in Stage 3).
4. **Syntax-Preserving `<tool_response>` Loss Schedule (`--w_tool 0.22 -> 0.055`) + Dynamic Category-10 Empty-`{}` Mask**.

## Verification Gates Passed
- Static & security audit (`budget.json`, `0` `/data/dev`, `0` `/dev/shm`, `0` pointer/copy/TTA scanner matches).
- 2-rank DDP `/data/train` + `/data/train/extra` run (`rcs=[0,0]`, `extra_bins_total=25` across all `9` subsets, `mp_osc drift=0.0`, `args_prior lse=0.0`) + synthetic headerless fallback (`args_prior.active=False`).
- Official `python3 -m nanotb.score --stateless --gpus 0` (`roundtrip_check=True`, `offsets_check=True`, `causal_max_diff=0.0`, `stateless_max_diff=0.0`).
