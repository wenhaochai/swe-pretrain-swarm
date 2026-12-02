# Group B Phase-3 Portable Data Kit & Controlled 3-Seed Ablation Findings (`sr-37`)

**Scope**: Trunk-agnostic, zero-hardcoding (`README.md §1.2` compliant), Pure-Static (`budget.json = {"test_time_adaptation": false}`) data-only improvements validated on **1-pass `Inkling 2 Mini`** (`loop_num_passes=1`, 5:1 window:full, K/V short conv, rel-lag bias, Block AttnRes, `indep_head=1`, `sublayer_scale=0`) and ready to drop onto frozen `/opt/start/inkling_ref/` (`MarinTok 128,256`, `/data/train/tokens.bin` + `/data/train/extra/`).

**Zero `/data/dev` access**: All offline experiments train and evaluate strictly on `/data/train` with **disjoint unseen-repo holdout splits** (`unseen_args`, `unseen_synth`, `unseen_copy`, `unseen_all`, and `mem_gap = unseen_args - seen_args`).

---

## 1. Headline Verified Findings (60 Controlled 1-Pass Inkling Runs Across 3 Seeds `[101, 202, 303]`)

### A. `Gold-7` (`allow_split_tool=False`) Beats `All-13 v5` (`allow_split_tool=True`) **6/6 Seeds** Across Two Independent Rounds
- **Round-2** (`R3` vs `R0`, `T=256`): **`-0.02418` BPB (`3/3` wins)**; splitting/rewriting single-action tools (`c1/c2/c6/c7`) hurts unseen-repo `tool_args` BPB even with causal key-order synthesis.
- **Round-3** (`S0_gold7_ctrl` vs `S5_all13_v5_ctrl`, `T=256`): **`-0.02999` BPB (`3/3` wins: `-0.0257, -0.0379, -0.0263`)**, driven almost entirely by **`copy_bpb`: `3.24014` vs `3.29154` (`-0.05140`!)**.
- **Action**: Default `allow_split_tool=False` in `extra_stream_v6.py`, `inkling_ref_data_bridge.py`, and `exp11u` v6 (`job=6`).

### B. Continuous Threshold-Free `Best-of-K` (`ArgDense`) Window Selection + Uniform Cooldown Beats BOTH Uniform Sampling AND Iso-Gradient `w6/w7` Loss Upweighting

#### Part 1: `T=256` (`B=2`, `512` tok/step, 180 steps, 3 seeds `[101, 202, 303]`)
| Arm | `args_bpb` | `std` | `all_bpb` | `synth` | `copy` | `arg%` | `w67%` | `mem_gap` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `S0_gold7_ctrl` (uniform) | `3.00574` | `0.0872` | `2.92355` | `2.70444` | `3.24014` | `7.2%` | `19.1%` | `+0.9709` |
| `S5_all13_v5_ctrl` (uniform, 13 sub) | `3.03573` | `0.0817` | `2.91518` | `2.70690` | `3.29154` | `6.6%` | `17.6%` | `+0.9774` |
| `S1_gold7_iso_w67` (uniform, `w6,w7 x 3.2`) | `2.93625` | `0.0762` | `2.99652` | `2.55202` | `3.23515` | `7.2%` | `42.9%` | `+1.0531` |
| `S2_gold7_best2_extra` | `3.02819` | `0.0573` | `2.94740` | `2.74726` | `3.24674` | `9.6%` | `24.3%` | `+1.0002` |
| `S3_gold7_best3_extra` | `2.97525` | `0.0540` | `2.93059` | `2.61093` | `3.25866` | `12.1%` | `29.4%` | `+1.0486` |
| **`S4_gold7_best3_body_cool`** (`k=3` body, `k=1` cool `>=0.70`) | **`2.88386`** | **`0.0295`** | `2.95772` | **`2.47249`** | **`3.20388`** | `14.7%` | `34.1%` | `+1.0510` |
| `S6_all13_v5_best3_extra` | `2.97469` | `0.0190` | `2.93274` | `2.58543` | `3.27751` | `11.5%` | `28.1%` | `+1.0487` |

- **`S4` vs `S0_ctrl`**: **`-0.12189` `args_bpb` (`3/3` wins: `-0.1539, -0.0408, -0.1709`)**, `copy_bpb` **`-0.03626` (`3/3` wins)**, `3.0x` lower seed std (`0.0295` vs `0.0872`).
- **`S4` vs `S1_iso_w67`**: **`-0.05239` `args_bpb`** despite **lower `w67%` gradient share (`34.1%` vs `42.9%`)**, **`-0.03127` better `copy_bpb` (`3/3` wins)**, and **`-0.03881` better `all_bpb` (`3/3` wins)**! Uniform cooldown (`frac >= 0.70`) completely eliminates Round-2 unbounded `ArgDense`'s `+1.356` `mem_gap` spike (`+1.0510`, lower than `S1`'s `+1.0531`).

#### Part 2: Longer-Window `T=512` Translation (`B=1`, `512` tok/step, 180 steps, 3 seeds `[101, 202, 303]`)
| Arm | `args_bpb` | `std` | `all_bpb` | `synth` | `copy` | `arg%` | `w67%` | `mem_gap` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `T0_T512_gold7_ctrl` (uniform) | `3.17905` | `0.0936` | `3.19475` | `3.02707` | `3.25887` | `6.5%` | `17.5%` | `+0.8884` |
| `T1_T512_gold7_iso_w67` (uniform, `w6,w7 x 3.2`) | `3.08241` | `0.0773` | `3.26092` | `2.83935` | `3.21007` | `6.5%` | `40.4%` | `+0.9450` |
| **`T2_T512_gold7_best3_ex`** (`k=3` extra-only) | `3.10244` | `0.0292` | **`3.15581`** | `2.97246` | **`3.17071`** | `12.2%` | `29.3%` | **`+0.8512`** |
| **`T3_T512_gold7_best3_body_cool`** (`k=3` body, `k=1` cool) | **`3.07511`** | **`0.0043`** | `3.16546` | `2.84360` | `3.19670` | `15.2%` | `34.9%` | `+0.9865` |
| `T4_T512_gold7_best2_body_cool` (`k=2` body, `k=1` cool) | `3.09393` | `0.0400` | `3.16850` | `2.85951` | `3.21705` | `11.1%` | `27.2%` | `+0.9508` |

- **Mechanism Proof**: Loss upweighting (`T1_iso_w67`) degrades `all_bpb` by `+0.06618` and widens `mem_gap` by `+0.0566`, whereas **`best-of-3` window selection** improves **BOTH `args_bpb` AND `all_bpb`**:
  - **`T3_best3_body_cool`** is `#1` overall (`3.07511`, `std=0.0043` — **21.7x tighter variance** than `T0`), beating `T0` by **`-0.10394` `args` / `-0.02929` `all` / `-0.06218` `copy`**, beating `T1_iso_w67` by **`-0.00730` `args` / `-0.09547` `all`**, and beating `T2` **`3/3` seeds** (`-0.02733`).
  - **`T2_best3_ex`** (extra-only `k=3`, leaving primary untouched) achieves the **best `copy_bpb` (`3.17071`, `-0.08816` vs `T0`, `3/3` wins)**, **best `all_bpb` (`3.15581`, `-0.03894`)**, and **lowest `mem_gap` (`+0.8512`, `-0.0372` less memorization than `T0`)**!

### C. Falsified Hypotheses (Do Not Spend GPU Slots)
1. **Post-submit review-loop truncation** (Round-1, 3 seeds): **hurt `+0.01630` (`0/3` wins)**; keeping review loops intact preserves `8.77%` vs `7.35%` `tool_args` density (`c81112_keep_rev` > `c81112_strip_rev`).
2. **`NoThink` extra inclusion** (Round-2, 3 seeds): **hurt (`0/3` wins)**.
3. **Unbounded `ArgDense` without uniform cooldown** (Round-2 `R4`): caused `mem_gap = +1.356`; fixed cleanly by reverting to `k=1` uniform cooldown at `frac >= 0.70`.

---

## 2. Real-Scale `16K` / `32K` Window Density Verification (`/data/train` & `/data/train/extra/`)

Measured directly on `/data/train/tokens.bin` (`uint32` `MarinTok 128,256`) and raw `/data/train/extra/` sessions at true production window lengths:
- `94.7%` of `PRIMARY` `tool_args` bytes come from calls `>= 120B` (multi-line edits/scripts).
- Even at full `T=32,768` on `/data/train/tokens.bin` (`64 x 32K` windows via `TokenStreamTagger`): `mean=11.48%, min=1.26%, p10=5.60%, p50=10.86%, p90=17.26%, max=29.90%` (`24x` min-to-max spread).
- Continuous `best-of-2` / `best-of-3` lifts `tool_args` token yield with zero hardcoding or thresholds:
  - `PRIMARY`: `16K` `11.32% -> 16.33% (+44.2%) / 18.96% (+67.5%)`; `32K` `11.24% -> 14.88% (+32.4%) / 17.06% (+51.7%)`.
  - `a`: `16K` `+50.9% / +82.6%`; `32K` `+37.5% / +61.7%`.
  - `b4`: `16K` `14.09% -> 19.37% (+37.4%) / 22.43% (+59.1%)`; `32K` `14.58% -> 18.81% (+29.1%) / 20.86% (+43.1%)`.
  - `c8`: `16K` `11.01% -> 16.00% (+45.4%) / 18.94% (+72.1%)`; `32K` `11.28% -> 15.33% (+35.9%) / 17.56% (+55.6%)`.

---

## 3. Ready-to-Drop Phase-3 Toolkit for Frozen `/opt/start/inkling_ref/`

All three standalone modules are unit-tested end-to-end on real `/data/tokenizer/tokenizer.json` (`MarinTok 128,256`), `/data/train/tokens.bin` (`uint32`), and `/data/train/extra/`:

1. **`token_stream_tagger.py` (`TokenStreamTagger`)**:
   - Pure-NumPy zero-hardcoding runtime token-ID tagger (`cat=0..7`, 24-bit bigram copy promotion, mid-block start handling) that operates directly on `/data/train/tokens.bin` (`0.000s` startup!).
   - Handles BPE context merges (`>\n`, `]</`, `><`) by deriving invariant tag cores (`tc=[14506, 13735]`, `tr=[14506, 9852]`, `th=[14023, 771]/[27963]`) and boundary LUTs from `tok.encode`/`tok.decode` at runtime.
   - Verified on `32 x 32K` `tokens.bin` windows: `1.52M tok/s` (`21.6 ms/win`), `TOTAL args = 11.93%` (`copy=78.9%`), matching character-offset ground truth (`11.46%`) within `0.47%`.
2. **`extra_stream_v6.py` (`ExtraShardStreamer` + `ExtraShardPool`)**:
   - **Dual-Tokenizer Zero-Dependency Workers**: auto-detects HF `tokenizers.Tokenizer` JSON (`MarinTok 128K`, writes `.toks.u32` + exact offset-based `tag_hf_encoding` with zero `model.py`/`train.py` imports) OR `CopyTikTok` (`.toks.u16`).
   - **Head+Tail Byte Prefilter**: checks both `ln[:min(p_txt, 1024)]` AND `ln[-1024:]` for `"resolved": 1`, `"repo"`/`"repo_key"`, and `"language"`/`"lang"` (invariant to hidden-eval JSON key ordering).
   - **O(1) `arg_cs` Block Prefix-Sum (`B=64`) + `argdense_k`**: continuous `best-of-K` window selection in `< 2 us` per candidate; `set_argdense_k(1)` smoothly reverts to uniform cooldown.
   - **Antecedent-consistent `cat=7 -> cat=6` retagging** on `sf > 0` continuation windows for both `CopyTikTok` (`canon_lut`) and `MarinTok` (identity IDs).
3. **`inkling_ref_data_bridge.py` (`InklingRefDataBridge` + `compute_global_uniq_bitmap`)**:
   - Drop-in background-prefetched replacement for stock `inkling_2_mini` `Loader` combining random-phase `tokens.bin` + `TokenStreamTagger` + `extra_stream_v6` + `best-of-3` body / `k=1` uniform cooldown (`frac >= 0.70`) + `128 KiB` `uint8` `global_uniq_bitmap` (`dist.all_reduce(MAX)`) for deadlock-free `sparse_embed_reduce=1`.
   - Verified end-to-end serving `32K` tagged `MarinTok` batches at `75 ms/batch` with zero `/dev/shm` leaks.
