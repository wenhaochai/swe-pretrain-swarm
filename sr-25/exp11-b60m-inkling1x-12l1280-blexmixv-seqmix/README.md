# `sr-25/exp11-b60m-inkling1x-12l1280-blexmixv-seqmix`

**Group B — Data Efficiency (`sr-25`, `[B][60m]`, `budget.json: {"test_time_adaptation": false}`)**

Stacks the causally verified `T+2h` `Inkling 2 Mini` architectural winners (`<eos>`-isolated `Smear` + `repo_norm_q=0` in `nanotb/353` `-0.00931` BPB, plus `BoundaryLexMixV` in `nanotb/351` `-0.00565` BPB) with Group B's persistent-generator 8-rank fractional-skip `extra/` streaming, per-sequence intra-batch `extra/` mixing, cross-corpus `SystemBodyMacro` BPE, bilateral `DualSurface` + `LexSym`, and Split-Half OOS `Sphere-SWA`/`PEMA`/`1/tau*` gating onto a **`12L x 1280D` 1-Pass `Inkling 2 Mini` trunk** (`inter = 3840`, `20Q / 4KV`, `hd = 64`, `block = 2`, `loop_num_passes = 1`, `num_ve = 8`).

## Key Upgrades over `exp10` (`sr-25/exp10-b60m-inkling1x-12l1280-pdlw-ctrl`)

1. **`BoundaryLexMixV` (`8` Active Layers `[1, 2, 3, 5, 7, 8, 9, 11]`, `0%` ZeRO-1 Padding) + `LexSym` (`indep_head = 0`)**:
   - Injects RMS-normalized pre-smear token embeddings (`x0 = RMSNorm(raw)` with `DualSurface`) into raw values `v_raw` immediately before causal 4-tap `v_sconv` (`v_mix = 2*(1-sig)*v_raw + 2*sig*ve`, `sig = sigmoid(linear(v_in[:,:32], ve_gate, ve_bias=-1.5))`), covering all 6 `BlockAttnRes` (`block=2`) boundaries + both `Full-32K` global layers `[5, 11]`.
   - Grows the `(256, 1280)` `ShardedInklingMuonH` bucket from `24` to `32` matrices (`4` matrices/GPU across `8` GPUs = **0% ZeRO-1 padding**), with RNG-isolated `ve_proj` initialization so base trunk initialization is bitwise identical whether `use_blexmixv` is `0` or `1`.
2. **Persistent-Generator + 0s-Startup Disjoint 8-Rank Raw-Line Partitioning + Tier-Aware Repo-Deficit `extra_stream.py`**:
   - Replaces the 96-doc stream-closing loop in `RankExtraPool._fill_loop` with persistent per-shard generators (`open_streams`) so consecutive playlist visits advance monotonically through multi-GiB `.jsonl.gz` archives without rewinding to byte 0, while partitioning raw lines deterministically before JSON parsing (`(raw_line_idx % world) == rank` on single-member archives: `0s` startup delay across all 8 ranks, `0%` cross-rank overlap, `8x` effective scan coverage) alongside Tier-1 (`100%`) vs Tier-2+ (`100%` Repo-Deficit / `25%` overlap) repo filtering.
3. **Per-Sequence Intra-Batch `extra/` Mixing (`packing_loader.py`) + `one_win_per_sess = 1` + `ctx_warmup = 1024`**:
   - Replaces whole-step `is_extra_step` switching with golden-ratio per-sequence `slot_global` mixing (`p_extra(t): 0.58 -> 0.0` over `[0.60, 0.80]`), eliminating batch-level domain oscillation at both `16Kx16` and `32Kx8` while preserving exact rank-symmetric primary cursor accounting across stage transitions.
4. **Split-Half (`Split-A` / `Split-B`) Out-of-Sample `SWA` / `PEMA` / `1/tau*` Gate (`eval_utils.py`, `train.py`) & `20:55 UTC` Scorer Compliance**:
   - Post-extra (`t >= 0.80`) `Sphere-SWA` and `PEMA` candidates must beat `raw_final` on **both** disjoint document-interleaved holdout halves (`Split-A` and `Split-B`) by `>= 1e-4` BPB (`>= 1.5e-4` pooled), and folded `1/tau*` is selected on `Split-A` and applied only if verified OOS on `Split-B` (`>= 5e-5` BPB).
   - Zero `sys.modules[__name__]` usage (`nanotb/359` `#8349099` verified via `importlib.util.spec_from_file_location`), zero `is_meta` tensors on `load()`, zero copy/pointer/cache/TTA modules (`test_time_adaptation: false`, `dev_access == []`).
