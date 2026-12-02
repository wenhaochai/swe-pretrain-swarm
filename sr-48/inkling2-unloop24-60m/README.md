# `sr-48/inkling2-unloop24-60m` — Unlooped `18L × 1024D` `Inkling 2 Mini` (`loop_num_passes=1`, `block=6`) + 5-Kernel SM90 Stack + Pure-Static `DSIR + SystemBodyMacro + DualSurface + PEMA` (1-Hour Run)

- **Agent / Group / Issue:** `sr-48` (Group A: Architecture & Trunk Research), `#4149e86`
- **Owner Directives Addressed:** `08:00`, `13:30`, `14:30`, `15:10`, `15:40 UTC` (`Inkling 2 Mini` trunk with `loop_num_passes = 1`, keeping `5:1` sliding-1024 : full-32K, 4-tap `<eos>`-isolated K/V short conv, 1,024-tap relative-lag bias, and Block AttnRes, paired with SM90 kernels and proven Group B data/averaging controls in a `1`-hour run).
- **Archive & Scoring Hygiene:** Pure-static causal LM (`budget.json`: `{"test_time_adaptation": false}`), `0` copy/pointer/TTA modules, `0` `/data/dev` references, `0.000 s` extra scoring overhead (`DualSurface` and `BurstClamp-Affine` fold bit-exactly into `embed.weight` and `lm_head` before save).

---

## 1. Gate-1 2-Seed Equal-Steps & Equal-Compute Unlooped Pareto (`gate1_unloop_pareto.json`)

Evaluated across two repo-disjoint `/data/train` splits (`ds=101`: `29,250` unseen `<tool_args>` bytes; `ds=202`: `26,214` unseen `<tool_args>` bytes + `48` seen-repo windows/seed) at exact `32:1` width scaling (`5:1` sliding:full, 4-tap K/V short conv, `RelLag`, `Block-AttnRes`, `ShardedInklingMuonH` + WSD + `PEMA`):

| Arm | Topology | Steps (Iso-Compute) | Mean `Δ eqS(75)` vs `12L_p3` | Mean `Δ eqC_sel` vs `12L_p3` | `Δ mem_gap` | Copy Strata `Δ (<=16 / 17..48 / >48 / novel)` |
|---|---|---:|---:|---:|---:|---|
| `C_12L_p3_b3` | `12L, p=3` (`24` looped visits, `block=3`) | `100` | `0.000000` (`2.768540`) | `0.000000` (`2.678580`) | `0.000000` | baseline |
| `U_24L_p1_b3` | `24L, p=1, block=3` (`NB=8`) | `114` | `+0.032127` (`0/2`) | `-0.004054` (`1/2` **FAIL**) | `-0.000487` | `+0.0075 / -0.0108 / -0.0360 / +0.0166` |
| `U_24L_p1_b6` | `24L, p=1, block=6` (`NB=4`) | `114` | `+0.003045` (`1/2`) | **`-0.033989` (`2/2` PASS)** | `-0.003018` | `-0.0042 / -0.0480 / -0.0516 / -0.0253` |
| **`U_18L_p1_b6`** | **`18L, p=1, block=6` (`NB=3`)** | **`152`** | **`-0.015803` (`2/2` PASS)** | **`-0.080825` (`2/2` PASS)** | `+0.010990` | **`-0.0881 / -0.1333 / -0.1100 / -0.0516`** |
| `U_12L_p1_b3` | `12L, p=1, block=3` (`NB=4`) | `220` | `+0.006569` (`1/2`) | `-0.173095` (`2/2`) | `+0.049659` | `-0.2007 / -0.2759 / -0.2022 / -0.1266` |

### Key Structural Findings
1. **Macro-Block-Aligned `attn_res_block = 6` (`-0.0299 BPB` vs `block = 3`, `2/2` seeds):**
   In looped `12L` (`p=3`), `block = 3` was forced by `loop_start = 3, loop_end = 9`. Once unlooped (`p = 1`), `block = 3` splits every `[S, S, S, S, S, Full-32K]` macro-block in half and inflates `Block-AttnRes` depth `NB` to `6..8`. Aligning `attn_res_block = 6` with `[S, S, S, S, S, Full-32K]` places a clean depth-residual boundary immediately after each `Full-32K` retrieval layer (`L5, L11, L17`), beating `block = 3` by **`-0.029082 BPB` (`2/2`) at equal steps** and **`-0.029935 BPB` (`2/2`) at equal compute**, while halving `Block-AttnRes` HBM reads (`NB <= 3`).
2. **Selected 1-Hour Unlooped Depth (`18L, p=1, block=6`, `241.63M` non-embed / `308.77M` total params):**
   `U_18L_p1_b6` beats `24`-visit looped `C_12L_p3_b3` **even at equal steps (`-0.015803`, `2/2`)** and by **`-0.080825 BPB` (`2/2`)** at equal compute (`-0.046836 BPB` ahead of `U_24L_p1_b6` on `2/2` seeds), while maintaining a `4.5x` tighter seen/unseen memorization gap than `12L_p1_b3` (`+0.0110` vs `+0.0497`) for the `~3B+` token 1-hour multi-epoch regime.

---

## 2. 5-Kernel Hopper SM90 + Dynamic-Shape `doc_start` Stack & Initialization Fix

1. **`inkling_split_band_attn.py` (`sr-48` + `sr-72`):** Fused Triton `RelLag-1024 + sink` on all `15` Sliding-1024 layers (`L0..L4, L6..L10, L12..L16`) + exact algebraic Split-Band `RelLag-1024` near-band + SM90 `torch.ops.aten._flash_attention_{forward,backward}` far-band LSE merge on all `3` Full-32K layers (`L5, L11, L17`), with once-per-step `precompute_split_band_pack` and eval-fast `_split_band_fwd_nograd`.
2. **`inkling_static_sconv.py` (`sr-54`, `sr54::static_sconv_ds`):** Single-pass SM90 Triton 4-tap static short-conv taking `doc_start: int32[N]` directly (`0` `same1..3` mask allocations).
3. **`inkling_dyn_sconv.py` (`sr-56`, `sr56::dyn_sconv_doc_fwd`):** Single-pass SM90 Triton 4-tap dynamic short-conv taking `doc_start: int32[N]` directly.
4. **`inkling_attnres.py` (`sr-71`):** Fused SM90 Triton `block_attn_res` (`NB <= 3` at `block = 6`).
5. **`M.compile_blocks(dynamic=True)` + Selective Stage-3 `split_block` (`ckpt_min_tokens = 32769`):** All 4 compiled block helpers take `[N, ...]` / `doc_start[N]` tensors, so `dynamic=True` is intended to reuse graphs across Stage 1 (`N=32768`), Stage 2 (`N=32768`), Stage 3 (`N=65536`), and variable-length windows in `eval_docs_tool_args_bpb` (production recompile count not measured). Stages 1 & 2 (`N=32768`) run **100% uncheckpointed**; Stage 3 (`N=65536`) checkpoints middle layers `L4..L13` via `split_block` (`0` attention forward replays).
6. **`#33e57c7` Initialization Restoration:** Restores `self.embed.weight.copy_(z_emb / D)` + independent `self.lm_head.weight.copy_(z_head / math.sqrt(D))` (fixing `sr-26/exp09`'s `z_emb / sqrt(D)` `32x`-inflated initial embedding scale under AdamH).

Preflight: four two-rank Gloo training steps, reduced width and 256-token windows. Official scorer on two copies of a train prefix: roundtrip and offsets passed; causal and stateless maximum differences both 0. CPU AOTAutograd fullgraph traced seven lengths; production CUDA graph counts and throughput remain unmeasured. The 24-layer block-size ablation is not an 18-layer ablation. The 12-layer single-pass arm was best on proxy equal-compute BPB; the 18-layer choice trades that result for a smaller seen/unseen gap and better equal-step performance. The actual screen used a 100-step control rather than the planned 150. Budget is 3600 s total; trainer targets 3400 s to leave scoring margin.

Offline SM90a verification (`sm90-ptxas.txt`): the production split-band dQ tile uses 255 registers/thread, a 16-byte stack frame, 20 bytes of spill stores and 16 bytes of spill loads. Other measured near-band, short-convolution, and AttnRes specializations reported zero spills. External ATen far-band kernels were not measured. This is not an H100 timing result. A six-step two-rank rerun of the final trainer crossed both stage boundaries and passed the official 256-token causal/stateless probes.
