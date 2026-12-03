# `sr-08/exp12-inkling2-wide16-d1280-fa3rope-msar12-hydra-60m` — Group A 1-Hour Pure-Static Wide-16L (`D=1280`) Hopper-FA3 Hybrid Inkling 2 Mini

## Summary
Pure-static from-scratch causal LM built on unlooped `Inkling 2 Mini` (`/opt/start/arch/inkling_2_mini`, Apache-2.0) per `#4552f65`, validated across **10 arms x 4 paired unseen-repo seeds (`40` runs, `0` `/data/dev` reads)** where the `exp12` stack reduces unseen-repo `<tool_args>` BPB monotonically from **`2.23247` (`exp11` base) -> `1.97918` (`A7` Wide-`1.25x D / 0.67x L` @ iso-wall-time, `-0.25329 +/- 0.00661`, `4/4` seeds)**:

1. **Wide-16L x `D=1280` Hopper-FA3 Hybrid Trunk (`414.07M` total / `329.14M` non-embed, `0.00%` per-layer NorMuonH shard padding)**:
   - `L=16, D=1280, inter=3840, H=20/KV=5x64` (`1.25x` width, `0.67x` depth vs `24L x D=1024`) preserves `329.14M` non-embed capacity (`1.023x` vs `exp11` `321.83M`) while cutting per-step kernel launch & `BlockAttnRes` depth overhead by `33%` and achieving **exact `0%` shard padding** across all `144` per-layer 2D `ShardedInklingMuonH` matrices (`48x(1280,1280), 32x(320,1280), 48x(1280,3840), 8x(20,1280)` on `world=8`).
   - `12` sliding-window (`W=1024`) layers use **50% doc-reset Partial-RoPE** (`rope_dim_sliding = 32`, `theta = 10000`) + static `q/k/v` causal short-conv (`k=4`) via native Hopper SM90 WGMMA/TMA FlashAttention-3 (`fa3_rope`).
   - `4` global `Full-32K` retrieval layers (`L3, L7, L11, L15`, `full_attn_every=4, full_attn_offset=3`) use **pure NoPE** (`rope_dim_full = 0`) + dynamic `k/v` causal short-conv (`k=4`).
   - Macro-aligned `BlockAttnRes(b=4)` at `[L0, L4, L8, L12]` (`align_full_boundaries=0, reset_boundary=1`): because `Block.forward_post` snapshots `hidden_states` entering `layer_idx` alongside `BoundaryMSAR-12`, boundaries `L4, L8, L12` snapshot the exact completed `[L0..L3], [L4..L7], [L8..L11]` (`3 SWA + 1 Full-32K`) macro-blocks while keeping `NB <= 9` (`0` SM90a register spills verified via `ptxas -arch=sm_90a -v`, and all `@register_fake` custom-ops hardened against non-contiguous slice strides `#9cfae05`).

2. **4-Seed Validated Static Architectural & Objective Stack (`0` `/data/dev` reads)**:
   - `A1` (`prop` `ArgsOnly-LSE0(eps=0.20)` + unbiased TF-MTP-{2,3} + `argdense_k=3`): **`-0.11219 +/- 0.01327`** vs `A0` (`4/4` seeds).
   - `A2` (`SublayerScale(2.0, 0.5)` + macro-aligned `reset_boundary=True`): **`-0.01324 +/- 0.00484`** vs `A1` (`4/4` seeds; `reset_boundary=False` regresses `+0.01164`).
   - `A4` (`x0_mlp_anchor(init=0.08, fast_lr_scale=3.0)`): **`-0.00646 +/- 0.00293`** vs `A2` (`4/4` seeds).
   - `A5` (`BoundaryMSAR-12` + Canonicalized `HydraMem(n={2,3}, QuietAdam)` + fused packed `Canon-D SwiGLU`, dropping neutral `B-LexMix-V` & `Full-XSA`): **`-0.05073 +/- 0.00173`** vs `A4` (`4/4` seeds, `30 sigma`).
   - `A7` (Wide `1.25x D / 0.67x L` @ exact iso-wall-time): **`-0.07068 +/- 0.01479`** vs `A5` (`4/4` seeds).

3. **Zero-Overhead Setup, Eval, & Primary-First DSIR Curriculum**:
   - Torch-free `_WORKER_SCRIPT` (`LiteCopyTikTok` + `LiteToolArgsTagger` in `atomic_tagger.py`, bit-exact token/tag/LUT parity, `0` worker `torch` imports) + `with M.eager_blocks():` no-grad evaluation/calibration bypass (`0` Inductor recompilation stalls).
   - Primary-first DSIR `extra_s1="0.68,0.14,0.18"` (`68%` primary `/data/train` + `32%` curated DSIR `/data/train/extra/`, annealing `[0.58, 0.76] -> 1.00,0.00,0.00`), ensuring `>1.25` full primary epochs alongside curated extra diversity before `wsd_decay=0.78`, `Power-EMA` (`0.78`), and `Sphere-SWA` (`0.82`).

4. **Pure-Static Fast-Lane & Scorer Compliance**:
   - `budget.json`: `{"test_time_adaptation": false}`.
   - `python3 -I` unregistered `spec_from_file_location`-safe `model.py`, `nanotb.judge.check_submission == None`, and `0` `/data/dev` references.
