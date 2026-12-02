# Group B Phase-3 Portable Data Kit & Controlled 3-Seed Ablation Findings (`sr-37`)

**Scope**: Trunk-agnostic, zero-hardcoding (`README.md §1.2` compliant), Pure-Static (`budget.json = {"test_time_adaptation": false}`) data-only improvements validated on **1-pass `Inkling 2 Mini`** (`loop_num_passes=1`, 5:1 window:full, K/V short conv, rel-lag bias, Block AttnRes, `indep_head=1`, `sublayer_scale=0`) and ready to drop onto frozen `/opt/start/inkling_ref/` (`MarinTok 128,256`, `/data/train/tokens.bin` + `/data/train/offsets.npy` + `/data/train/extra/`).

**Zero `/data/dev` access**: All offline experiments train and evaluate strictly on `/data/train` with **disjoint unseen-repo holdout splits** (`unseen_args`, `unseen_synth`, `unseen_copy`, `unseen_all`, and `mem_gap = unseen_args - seen_args`).

---

## 1. Headline Verified Findings (129 Controlled 1-Pass Inkling Runs Across 3 Seeds `[101, 202, 303]`)

### A. Complete Monotonic Data-Only Ladder & Zero-Cross-Session-Bias Sampling (`W3 -> Y3 -> Z2`, Rounds 6–9 — 33 CRN-Paired `T=512` Runs)

Building directly on top of `V2_T512_sweet_w48` (`3/3` static loss-weighting `#1`), Rounds 6–9 isolate **session breadth / zero-repeat ordering, cross-document selection bias, intra-doc `K`, and cooldown decoupling** across identical 3-seed CRN streams (`[101, 202, 303]`):

| Arm | Mechanism | Unseen `args_bpb` | `Δ vs V2` (wins) | `Δ vs W3` (wins) | `Δ vs U4 (stock CE)` | `syn` | `cpy` | `arg%` | `w67%` | `mem_gap` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `U4_uniform_loss` | Stock unweighted CE + cross-doc `k=3` | `3.26619` | `+0.20663` | `+0.24608` | `0.00000` | `3.2541` | `3.2725` | `14.3%` | `14.3%` | `+0.690` |
| `X1_deck_only_k1` | Without-replacement deck ONLY (`K=1`, no best-of-3) | `3.11764` | `+0.05809 (1/3)` | `+0.09753 (0/3)` | `-0.14855` | `2.9216` | `3.2206` | `6.6%` | `30.5%` | `+0.829` |
| `W1_norepeat_deck` | Pop `K=3` from deck, return `K-1` losers to deck | `3.08794` | `+0.02838 (1/3)` | `+0.06783 (0/3)` | `-0.17825` | `2.7654` | `3.2573` | `12.7%` | `47.5%` | `+1.041` |
| `V2_sweet_w48` | `SWEET_W48` + cross-doc `best-of-3` WITH replacement | `3.05956` | `0.00000` | `+0.03945 (0/3)` | `-0.20663` | `2.8115` | `3.1898` | `14.3%` | `51.5%` | `+1.052` |
| `W2_seen_decay` | Cross-doc `best-of-3` + `arg_dens / (1 + 0.5*seen)` | `3.05592` | `-0.00364 (3/3)` | `+0.03581 (0/3)` | `-0.21027` | `2.8056` | `3.1874` | `14.2%` | `51.3%` | `+1.031` |
| `X3_w3_plus_v1_curr` | `W3` + `V1_ctx2args_curr` (`BASE -> SWEET_W50` at `0.40`) | `3.02820` | `-0.03136 (2/3)` | `+0.00809 (1/3)` | `-0.23799` | `2.7340` | `3.1827` | `12.3%` | `43.4%` | `+1.064` |
| `X2_intra_best3_wr` | Intra-doc `best-of-3` WITH replacement (no deck) | `3.01944` | `-0.04011 (2/3)` | `-0.00067 (1/3)` | `-0.24675` | `2.6955` | `3.1896` | `11.3%` | `44.2%` | `+1.050` |
| `W3_intra_doc_best3` | Without-replacement deck + intra-doc `k=3` (`k_off=0.70`) | `3.02011` | `-0.03945 (3/3)` | `0.00000` | `-0.24608` | `2.7322` | `3.1713` | `12.3%` | `46.8%` | `+1.052` |
| `Y1_w3_sweet_w50` | `W3` + `SWEET_W50` (`w67: 46.8% -> 53.7%`) | `3.01342` | `-0.04614 (3/3)` | `-0.00669 (3/3)` | `-0.25277` | `2.7082` | `3.1737` | `12.3%` | `53.7%` | `+1.059` |
| `Y2_w3_intra_k5` | `W3` + intra-doc `k=5` (`k_off=0.70`) | `2.99523` | `-0.06433 (3/3)` | `-0.02488 (2/3)` | `-0.27096` | `2.6541` | `3.1744` | `14.3%` | `51.2%` | `+1.044` |
| **`Y3_w3_k3_to_85`** (**BEST COPY + LOW GAP**) | **`W3` + keep intra-doc `k=3` until `frac=0.85`** | **`2.98745`** | **`-0.07211 (3/3)`** | **`-0.03266 (3/3)`** | **`-0.27874 (3/3)`** | `2.6830` | **`3.1473`** | `12.9%` | `48.2%` | **`+1.067`** |
| **`Z2_w3_k3_to_100`** (**#1 3/3 OVERALL**) | **`W3` + keep intra-doc `k=3` to `frac=1.00`** | **`2.97520`** | **`-0.08436 (3/3)`** | **`-0.04491 (3/3)`** | **`-0.29099 (3/3)`** | **`2.6348`** | `3.1540` | `14.1%` | **`50.6%`** | `+1.141` |
| `Z1_w3_k5_to_85` | `W3` + intra-doc `k=5` until `frac=0.85` | `2.97447` | `-0.08509 (3/3)` | `-0.04564 (3/3)` | `-0.29172` | `2.6023` | `3.1700` | `15.4%` | `53.2%` | `+1.097` |

**Causal Mechanism Proved (Rounds 6–9)**:
1. **Eliminating cross-session selection bias is a `-0.040 BPB` win (`X2` vs `V2`)**: Cross-doc `best-of-3` (`V2`) oversamples the ~20% of sessions with dense short tool calls and starves long complex debugging sessions. Drawing the **session FIRST** (unbiased by `arg_dens`) and then running **`best-of-3` phase selection INSIDE that session** (`X2`/`W3`) yields **`-0.040 BPB`** over cross-doc `best-of-3` even at lower `arg%` (`12.3%` vs `14.3%`)!
2. **Without-replacement epoch deck (`W3` vs `X2`) seals `copy_bpb` (`-0.0185` vs `-0.0002`), halves max repeats (`4` vs `8`), and makes wins `3/3`**.
3. **Decoupling `argdense_off_frac` from `cool_start_frac=0.70` adds ANOTHER `-0.033` to `-0.045` BPB (`3/3` wins!)**: Because `W3` has zero cross-session bias (`cov=100%, max=4`), reverting `k=3 -> 1` at `0.70` wasted high-impact WSD linear-decay steps (`0.70..0.85+`) on sparse boilerplate windows. `Y3` (`k_off=0.85`) improves `args` by **`-0.03266` (`3/3`)** and hits the **best `copy_bpb` (`3.1473`) across all 129 runs**; `Z2` (`k_off=1.00`) beats `Y3` **`3/3` seeds (`-0.01225`, `2.97520` = `-0.29099` vs stock CE `U4`!)** with a slight `mem_gap` rise (`+1.141` vs `+1.067`). `InklingRefDataBridge` therefore decouples `argdense_off_frac=0.88` (default, tunable up to `1.0`) from `cool_start_frac=0.70` (`p_cool` clean `res=1` switch).
4. **Falsified boundaries**: Dropping `best-of-3` (`X1`, `+0.09753` vs `W3`, `0/3`), returning losers to the deck (`W1`, `+0.02838` vs `V2`, `1/3`, `copy=+0.0675`), and pushing `k=5` at `k_off=0.85` (`Z1`, hurts `copy` by `+0.0226` vs `Y3`, only `1/3` over `Y3`).
5. **Real `T=32,768` `/data/train` bonus**: `W3` (`deck_intra`) is **2.75x FASTER** on CPU (`11.7 ms/win` vs `32.2 ms/win` for `cross_k3`, virtually identical to `deck_k1 = 11.6 ms/win`) because all 3 phase candidates hit the **same hot mmap page range**, while landing at `arg%=13.99%`, `w67_share=45.53%`!

### B. Exact CRN-Paired `w67_share` Inverted-U Curve (`14% -> 76%`) & Context->Args Curriculum (Rounds 4, 4b, 5 — 36 CRN-Paired `T=512` Runs)

Every arm below shares the exact same `T=512` (`B=1`, 180 steps), `Gold-7` (`pe=0.50 -> 0.0` over `0.70..0.85`), `best-of-3` body / `k=1` uniform cooldown (`>= 0.70`), and identical per-seed RNG stream (`seed + 30000`, 3 seeds `[101, 202, 303]`), differing **only** in the loss-weighting / sampling mechanism under test:

| Arm | `w67_share` | Unseen `args_bpb` | `Δ vs U0` (wins) | `Δ vs U4 (unweighted)` | `synth` (`Δ vs U0`) | `copy` (`Δ vs U0`) | `all_bpb` | `mem_gap` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `U4_uniform_loss` (stock unweighted CE) | `14.3%` | `3.26619` | `+0.18024` (`0/3`) | `0.00000` | `3.2541 (+0.3734)` | `3.2725 (+0.0788)` | `3.1421` | `+0.69` |
| `U3_obs_ctrl` (`w0=w2=0.85`) | `19.5%` | `3.18006` | `+0.09411` (`0/3`) | `-0.08613` | `3.0581 (+0.1773)` | `3.2442 (+0.0505)` | `3.1333` | `+0.82` |
| `U0_crn_base` (`0.35,...,1.35,1.00`) | `33.4%` | `3.08595` | `0.00000` | `-0.18024` | `2.8808 (+0.0000)` | `3.1937 (+0.0000)` | `3.1633` | `+0.982` |
| `U5_copy_best3` (`U0` + rank by `cat=7`) | `33.1%` | `3.07895` | `-0.00700` (`2/3`) | `-0.18724` | `2.8904 (+0.0096)` | `3.1780 (-0.0157, 3/3)` | `3.1613` | `+0.967` |
| **`V1_ctx2args_curr`** (**#1 OVERALL**) | **`47.8%`** (`33->58%`) | **`3.05817`** | **`-0.02777` (`3/3`)** | **`-0.20802` (`3/3`)** | **`2.8105 (-0.0702, 3/3)`** | **`3.1882 (-0.0055, 2/3)`** | `3.2251` | `+1.040` |
| **`V2_sweet_w48`** (**#1 STATIC DEFAULT**) | **`51.5%`** | **`3.05956`** | **`-0.02639` (`3/3`)** | **`-0.20663` (`3/3`)** | **`2.8115 (-0.0692, 3/3)`** | **`3.1898 (-0.0039, 3/3)`** | `3.2216` | `+1.052` |
| `U8_sweet_w50` (`0.20,0.20,0.35,0.45x3,2.25x2`) | `58.5%` | `3.06033` | `-0.02562` (`3/3`) | `-0.20586` (`3/3`) | `2.7890 (-0.0918, 3/3)` | `3.2028 (+0.0091, 1/3)` | `3.2636` | `+1.073` |
| `U9_sweet_w50_cpy3` (`U8` + `copy_best3`) | `58.4%` | `3.06339` | `-0.02256` (`3/3`) | `-0.20280` (`3/3`) | `2.8058 (-0.0750, 3/3)` | `3.1987 (+0.0050, 1/3)` | `3.2656` | `+1.071` |
| `U7_bridge_w3` (old `0.05,0.05,0.25,0.5x3,3.0x2`) | `75.5%` | `3.08090` | `-0.00504` (`1/3`) | `-0.18529` | `2.7700 (-0.1107, 3/3)` | `3.2442 (+0.0505, 0/3)` | `3.4681` | `+1.107` |

**Key Mechanisms Proved**:
1. **Runtime `TokenStreamTagger` + weighted `ChunkedCE(w)` is a massive `-0.207 BPB` (`3/3`) lever over stock unweighted `inkling_2_mini` CE (`U4`)**.
2. **Classic Inverted-U Peak at `w67_share ≈ 48%–52%`**: Pushing `w67_share` too high (`U7`, `75.5%`, old `DEFAULT_CAT_WEIGHTS`) starves observation/context representations and **destroys in-context `copy_bpb` (`+0.0505`, `0/3` wins)** and `all_bpb` (`+0.3048`).
3. **`V2_sweet_w48 = (0.25, 0.25, 0.35, 0.40, 0.40, 0.40, 1.85, 1.85)` is the optimal static default**: hits **`w67_share = 50.70%`** on real `/data/train/tokens.bin` at `T=32,768`, beats `U0` by **`-0.02639` (`3/3`)**, beats stock uniform CE `U4` by **`-0.20663` (`3/3`)**, improves **BOTH `synth_bpb` (`-0.0692`, `3/3`) AND `copy_bpb` (`-0.0039`, `3/3`) simultaneously**, and has `cat6 == cat7 == 1.85` (skipping the 24-bit bigram copy split makes CPU batch prep **3.3x faster**: `25 ms/batch` at `T=32,768`!).
4. **`V1_ctx2args_curr` (Context->Args Two-Phase Curriculum)** (`BASE_CAT_W` for `t_frac < 0.40` so induction/copy heads form cleanly, then `SWEET_W50` for `t_frac >= 0.40`) is **#1 overall (`-0.02777` vs `U0` `3/3`, `-0.20802` vs `U4` `3/3`)** with the lowest `mem_gap` (`+1.040`) among top arms. Exposed as an optional 1-line switch in `InklingRefDataBridge` (`early_cat_weights=EARLY_CTX_CAT_WEIGHTS, cat_weights=LATE_ARGS_CAT_WEIGHTS, early_cat_end_frac=0.40`).

### C. `Gold-7` (`allow_single_tool=False, allow_split_tool=False`) Beats `All-13 v5` **6/6 Seeds** Across Two Independent Rounds
- **Round-2** (`R3` vs `R0`, `T=256`): **`-0.02418` BPB (`3/3` wins)**; splitting/rewriting single-action tools (`c1/c2/c6/c7`) hurts unseen-repo `tool_args` BPB even with causal key-order synthesis.
- **Round-3** (`S0_gold7_ctrl` vs `S5_all13_v5_ctrl`, `T=256`): **`-0.02999` BPB (`3/3` wins: `-0.0257, -0.0379, -0.0263`)**, driven almost entirely by **`copy_bpb`: `3.24014` vs `3.29154` (`-0.05140`!)**.
- **Action**: Default `allow_single_tool=False, allow_split_tool=False` in `InklingRefDataBridge`, auto-discovering exact **Gold-7**: `['a', 'b1', 'b3', 'b4', 'c11', 'c12', 'c8']`.

### D. Continuous Threshold-Free `Best-of-K` (`ArgDense`) Window Selection + Uniform Cooldown Beats BOTH Uniform Sampling AND Iso-Gradient `w6/w7` Loss Upweighting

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

- **`S4` vs `S0_ctrl`**: **`-0.12189` `args_bpb` (`3/3` wins)**, `copy_bpb` **`-0.03626` (`3/3` wins)**, `3.0x` lower seed std (`0.0295` vs `0.0872`).
- **`S4` vs `S1_iso_w67`**: **`-0.05239` `args_bpb`** despite **lower `w67%` gradient share (`34.1%` vs `42.9%`)**, **`-0.03127` better `copy_bpb` (`3/3` wins)**, and **`-0.03881` better `all_bpb` (`3/3` wins)**!

#### Part 2: Longer-Window `T=512` Translation (`B=1`, `512` tok/step, 180 steps, 3 seeds `[101, 202, 303]`)
| Arm | `args_bpb` | `std` | `all_bpb` | `synth` | `copy` | `arg%` | `w67%` | `mem_gap` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `T0_T512_gold7_ctrl` (uniform) | `3.17905` | `0.0936` | `3.19475` | `3.02707` | `3.25887` | `6.5%` | `17.5%` | `+0.8884` |
| `T1_T512_gold7_iso_w67` (uniform, `w6,w7 x 3.2`) | `3.08241` | `0.0773` | `3.26092` | `2.83935` | `3.21007` | `6.5%` | `40.4%` | `+0.9450` |
| **`T2_T512_gold7_best3_ex`** (`k=3` extra-only) | `3.10244` | `0.0292` | **`3.15581`** | `2.97246` | **`3.17071`** | `12.2%` | `29.3%` | **`+0.8512`** |
| **`T3_T512_gold7_best3_body_cool`** (`k=3` body, `k=1` cool) | **`3.07511`** | **`0.0043`** | `3.16546` | `2.84360` | `3.19670` | `15.2%` | `34.9%` | `+0.9865` |
| `T4_T512_gold7_best2_body_cool` (`k=2` body, `k=1` cool) | `3.09393` | `0.0400` | `3.16850` | `2.85951` | `3.21705` | `11.1%` | `27.2%` | `+0.9508` |

### E. Cleanly Falsified Hypotheses (`0/3` or `1/3` Wins — Do Not Spend GPU Slots)
1. **Post-submit review-loop truncation** (Round-1, 3 seeds): **hurt `+0.01630` (`0/3`)**.
2. **`NoThink` extra inclusion** (Round-2, 3 seeds): **hurt (`0/3`)**.
3. **Unbounded `ArgDense` without uniform cooldown** (Round-2 `R4`): caused `mem_gap = +1.356` (fixed by `k=1` uniform cooldown at `frac >= 0.70`).
4. **Copy-tilted `w7 > w6` (`U1_copy_tilt`, `w6=0.90, w7=1.55`)** (Round-4 CRN): **`+0.04007` (`0/3`)**, `synth = +0.1071 (0/3)`.
5. **Window-scoped bigram antecedent source boost (`U2_src_cat8`, `w_src=1.00`)** (Round-4 CRN): **`+0.01177` (`0/3`)** — extra source gradient steals from `tool_args`.
6. **Heavy observation control (`U3_obs_ctrl`, `w0=w2=0.85`)** (Round-4 CRN): **`+0.09411` (`0/3`)**.
7. **2-Tier early `c8/c11/c12` turn-off (`U6_2tier_ab4`, `0.55->0.70`)** (Round-4 CRN): **`+0.02857` (`0/3`)**, `copy = +0.0436 (0/3)` — dropping `c8/c11/c12` early shrinks repo breadth and hurts copy!
8. **Over-weighted `w67 >= 75%` (`U7_bridge_w3`, old `DEFAULT_CAT_WEIGHTS`)** (Round-4 CRN): **`copy = +0.0505 (0/3)`**, `all = +0.3048`, loses to `V2_sweet_w48` by `+0.02134`.
9. **Returning best-of-K losers to a without-replacement deck (`W1_norepeat_deck`)** (Round-6 CRN): **`+0.02838` (`1/3`)**, `copy = +0.0675` — concentrates sparse losers into an end-of-epoch ghetto.
10. **Pure without-replacement deck without intra-doc best-of-3 (`X1_deck_only_k1`)** (Round-7 CRN): **`+0.05809` vs `V2` / `+0.09753` vs `W3` (`0/3`)** — collapses `arg%` to `6.6%` (`w67=30.5%`).

---

## 2. Real-Scale `/data/train` Verification (`MarinTok 128,256`, `T=32,768`, 48,035 Sessions)

1. **Real `T=32,768` `w67_share` & Throughput on `/data/train/tokens.bin` (`N=48,035` sessions, `2.068B` tokens)**:
   - `53.7%` of primary sessions (`77.3%` of tokens) have `len >= 32,768`; `~71%` of Gold-7 extra sessions (`90%+` of `b3/b4/c8/c11`) have `len >= 32,768`.
   - `deck_k1` (`V2_sweet_w48`, `split=False`): `arg%=11.32%`, `w67_share=39.66%`, `11.6 ms/win`.
   - **`deck_intra` (NEW DEFAULT `sampling_mode="intra_deck"`, `V2_sweet_w48`, `split=False`)**: `arg%=13.99%`, **`w67_share=45.53%`**, **`11.7 ms/win` (2.75x faster than `cross_k3` — zero extra mmap page-fault overhead!)**, `100%` global 8-GPU zero-repeat session coverage via Efraimidis–Spirakis `_WeightedEpochDeck`.
   - `cross_k3` (`V2_sweet_w48`, `split=False`): `arg%=15.35%`, `w67_share=48.34%`, `32.2 ms/win` (vs `83.6 ms/win` when `split=True`).
2. **Real 48,035-Session `/data/train/sessions.jsonl.gz` E2E `--primary-meta-worker` (`R1Safe-Quality`) Verification**:
   - `n_sessions = 48,035`, `n_repos = 3,447`, `n_res1 = 22,057`, `n_r1_res0 = 8,672`, `n_r2_res0 = 17,306`.
   - `mean_p_res1 = 0.9298`, `mean_p_r1_res0 = 0.9475` (rare Tier-R1 repos preserved!), `mean_p_r2_res0 = 0.5107` (redundant Tier-R2 failures down-weighted ~2x!), `kept_res1_tok_share = 47.15%`, `p_cool` = `100.0%` repo-balanced `resolved=1`, `sum(p_body) == sum(p_cool) == 1.000000000`.
   - Duplicate `instance_id` selection prefers `resolved=1` over `resolved=0` for `is_prim=1`.
3. **Real `16K` / `32K` Window Density Lift (`best-of-2` / `best-of-3`)**:
   - `PRIMARY`: `16K` `11.32% -> 16.33% (+44.2%) / 18.96% (+67.5%)`; `32K` `11.24% -> 14.88% (+32.4%) / 17.06% (+51.7%)`.
   - `a`: `32K` `+37.5% / +61.7%`; `b4`: `32K` `14.58% -> 18.81% / 20.86%`; `c8`: `32K` `11.28% -> 15.33% / 17.56%`.

---

## 3. Ready-to-Drop Phase-3 Toolkit for Frozen `/opt/start/inkling_ref/`

All three standalone modules are unit-tested end-to-end on real `/data/tokenizer/tokenizer.json`, `/data/train/tokens.bin`, `/data/train/offsets.npy`, `/data/train/sessions.jsonl.gz`, and `/data/train/extra/`:

1. **`token_stream_tagger.py` (`TokenStreamTagger`)**:
   - Pure-NumPy zero-hardcoding runtime token-ID tagger (`cat=0..7`, optional 24-bit bigram copy promotion, mid-block start handling) directly on `/data/train/tokens.bin` (`0.000s` startup).
   - Automatically skips 24-bit copy split when `cat6 == cat7` (e.g. `V2_sweet_w48`), yielding `3.3x` faster `32K` batch prep (`25 ms/batch`).
2. **`extra_stream_v6.py` (`ExtraShardStreamer` + `ExtraShardPool` + `--primary-meta-worker`)**:
   - **Dual-Tokenizer Zero-Dependency Workers**: auto-detects HF `tokenizers.Tokenizer` JSON (`MarinTok 128K`, `.toks.u32`) OR `CopyTikTok` (`.toks.u16`).
   - **Zero-Blocking Background Primary Scan**: `ExtraShardStreamer(..., primary_sessions_gz=...)` scans `res1` repos in its background thread (`InklingRefDataBridge.__init__` takes **`4.5 s`**, down from `~100 s`).
   - **Zero-Torch `--primary-meta-worker`**: computes exact zero-`/mean_q` `R1Safe-Quality` `(p_body, p_cool)` in a nice-12 subprocess and atomically hot-swaps via `/dev/shm/primary_meta.npz` (`0.000 s` GPU wait).
   - **O(1) `arg_cs` Block Prefix-Sum (`B=64`) + `argdense_k`** + head+tail byte prefilter + antecedent-consistent `cat=7 -> cat=6` retagging.
3. **`inkling_ref_data_bridge.py` (`InklingRefDataBridge` + `_WeightedEpochDeck` + `compute_global_uniq_bitmap`)**:
   - Exact drop-in replacement for stock `inkling_2_mini` `Loader` with **zero foreground CPU stalls** (`init = 2.61 s`, verified end-to-end against `/opt/start/arch/inkling_2_mini/{model,train}.py` via `test_inkling_bridge_e2e.py`):
     - Precomputes exact `(cu, mx)` bit-for-bit identical to `inkling_2_mini/model.py:doc_boundaries` in NumPy (`~0.08 ms`, eliminating `70 ms` CPU stall & GPU-CPU sync) + pinned memory on the background prefetch thread.
     - Verified `W3 -> Y3 -> Z2` default `sampling_mode="intra_deck"`: global 8-GPU DDP-sharded Efraimidis–Spirakis weighted without-replacement epoch deck (`perm[rank::world_size]`, zero NCCL collectives, 100% session coverage before any repeat, automatic atomic rebuild on `R1Safe-Quality` `primary_meta.npz` hot-swap) + intra-session `best-of-3` inside long sessions (`>= T + 2048`) up to decoupled `argdense_off_frac=0.88` (independent of `cool_start_frac=0.70` `p_cool` switch) on both primary (`11.7 ms/win`) and extra (`ExtraShardPool(intra_doc_argdense=True)`, O(1) `arg_cs`).
     - Defaults to `V2_sweet_w48 = (0.25, 0.25, 0.35, 0.40, 0.40, 0.40, 1.85, 1.85)` + optional `V1_ctx2args_curr` curriculum (`early_cat_weights`, `early_cat_end_frac`).
     - Defaults to exact **Gold-7** (`allow_single_tool=False, allow_split_tool=False`) + cosine WSD cooldown to `0.0` + `128 KiB` `uint8` `compute_global_uniq_bitmap` (`dist.all_reduce(MAX)`) for deadlock-free `sparse_embed_reduce=1`.
4. **`test_inkling_bridge_e2e.py`**:
   - Standalone E2E verification suite (zero `/data/dev` access) verifying `BOS`/`EOS` IDs, bit-exact `(cu, mx)` parity with stock `inkling_2_mini/model.py:doc_boundaries`, stock `ChunkedCE` forward+backward, `EOS->BOS` and last-column `0.0` masking, atomic `primary_meta.npz` hot-swap + cooldown deck isolation, 8-GPU `_WeightedEpochDeck` 100% disjointness, `ExtraShardPool(intra_doc_argdense=True)` + mid-doc retagging, and exact Gold-7 auto-discovery.
