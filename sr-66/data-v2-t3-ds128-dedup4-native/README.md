# sr-66 Data Track v2 — Treatment 3 (`sub_data_v2_t3`)

Built strictly on frozen `/opt/start/data_ref` v2 (`12L x 1024D` single-pass Inkling 2 Mini; all 11 trunk, kernel, lexical, eval, and optimizer `.py` modules are 100% SHA-256 identical to `/opt/start/data_ref`). Only `train.py`, `extra_stream.py`, `budget.json`, and `README.md` are modified.

## Validated Data & Tokenizer Stack (`T1 + T2 + T3`)
1. **DualSurface-Restoring Boundary-Exact BPE (`PAT_HOMO_DS128_CLEAN`, `--tok_pat homo_ds128`, `V=32,768`, `max_tok_len=32`, `min_freq=4`)**:
   - Preserves quote-prefixed identifier/symbol boundaries so `DualSurface` escape conjugate pairs recover `7x` (`bij=63` vs `9` in `PAT_HOMO_LBRACE128`, `phi_conj=397`), keeps atomic `"\}\}` right boundaries (`rbEx=100.0%`, `straddle=(0,0)`, `rt=0`), and raises `<tool_args>` compression to `4.461 B/tok` (`+25.5%` vs `ISO_HOMO_COPY_BPE_PAT`, `4.940 B/tok` overall).
   - Paired 2-seed `DualSurfaceHybridProbe` unseen-repo `resolved==1` `<tool_args>` BPB: `-0.25018` (`2/2` seeds) vs `ISO_HOMO_COPY_BPE_PAT` (`-0.07441` `2/2` vs `PAT_HOMO_LBRACE128`).
2. **Deduplicated System-Body BPE (`--sys_bpe_mode dedup4`) + Round-Robin `<tool_call>` Span Cap `16`**:
   - Strips repeated system-prompt macros from per-doc BPE slices while appending `min_freq` (`4`) deduplicated copies of each runtime-discovered system body so unseen/modified evaluation system prompts retain subword coverage without flooding BPE merges (`-0.03824` additional BPB `2/2` seeds; `-0.28841` cumulative vs `ISO_HOMO_COPY_BPE_PAT`).
3. **Dataset-Agnostic Native-Schema `/data/train/extra` Discovery (`--extra_native_only 1`) + Off-GIL Torch-Free Subprocess IPC (`extra_stream.py`)**:
   - Dynamically selects primary-schema native subsets (`direct_ratio >= 0.80`, zero hardcoded subset/tool/repo names), eliminating multi-tool transduced dilution while streaming Best-Fit `K=8` packed windows from a dedicated torch-free child worker (`0` main-process GIL contention, rank-synchronized `SplitMix64` slot coins, `--extra_zero_skip 1`).
4. **Target-Aligned Weyl QMC Windowing + Window-Causal `7 -> 6` Retagging + Calibrated Role Weights**:
   - Golden-ratio Weyl QMC `<tool_args>`-density windowing (`gamma=1.0`, `alpha=0.02`) across primary and extra streams, in-window `7 -> 6` false-copy promotion (`--win_copy_fix 1`), `--copysafe_hw 1`, `--ctx_warmup 2048`, 64-token tile-aligned `<eos>` tail padding (`_pad_tail_2048`), and calibrated role weights (`w_copy_src=0.50, w_think=0.08, w_tool=0.04`).
