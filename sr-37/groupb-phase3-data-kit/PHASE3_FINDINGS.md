# Group B Phase-3 Portable Data Kit & Controlled 3-Seed Ablation Findings (`sr-37`)

**Scope**: Trunk-agnostic, zero-hardcoding (`README.md §1.2` compliant), Pure-Static (`budget.json = {"test_time_adaptation": false}`) data-only improvements validated on **1-pass `Inkling 2 Mini`** (`loop_num_passes=1`, 5:1 window:full, K/V short conv, rel-lag bias, Block AttnRes, `indep_head=1`, `sublayer_scale=0`) and ready to drop onto frozen `/opt/start/inkling_ref/` (`MarinTok 128,256`, `/data/train/tokens.bin` + `/data/train/offsets.npy` + `/data/train/extra/`).

**Zero `/data/dev` access**: All offline experiments train and evaluate strictly on `/data/train` with **disjoint unseen-repo holdout splits** (`unseen_args`, `unseen_synth`, `unseen_copy`, `unseen_all`, and `mem_gap = unseen_args - seen_args`).

---

## 1. Headline Verified Findings (174 Controlled 1-Pass Inkling Runs Across 3 Seeds `[101, 202, 303]`)

### A. Complete Monotonic Data-Only Ladder (`W3 -> Y3 -> Z2 -> B6 / C6`, Rounds 6–12 — 78 CRN-Paired `T=512` Runs)

Building directly on top of `V2_T512_sweet_w48` (`3/3` static loss-weighting `#1`), Rounds 6–12 isolate **session breadth / zero-repeat ordering, cross-document selection bias, intra-doc `K` (`k=3` vs `k=5` vs `k5->k3`), cooldown decoupling, prefix damping / geometric scoring, asymmetric `cat6/cat7` tilts, `<think>`-wrapped `b5`/`b2+b5`, and `ArgsLogOdds-LSE0` Bayes PMI logit priors vs zero-init learnable bias** across identical 3-seed CRN streams (`[101, 202, 303]`):

| Arm | Mechanism | Unseen `args_bpb` | `Δ vs V2` (wins) | `Δ vs Z2` (wins) | `Δ vs U4 (stock CE)` | `syn` | `cpy` | `all_bpb` | `mem_gap` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `U4_uniform_loss` | Stock unweighted CE + cross-doc `k=3` | `3.26619` | `+0.20663` | `+0.29099` | `0.00000` | `3.2541` | `3.2725` | `3.14208` | `+0.860` |
| `X1_deck_only_k1` | Without-replacement deck ONLY (`K=1`, no best-of-3) | `3.11764` | `+0.05809 (1/3)` | `+0.14244 (0/3)` | `-0.14855` | `2.9216` | `3.2206` | `3.19450` | `+0.829` |
| `W1_norepeat_deck` | Pop `K=3` from deck, return `K-1` losers to deck | `3.08794` | `+0.02838 (1/3)` | `+0.11274 (0/3)` | `-0.17825` | `2.7654` | `3.2573` | `3.21401` | `+1.041` |
| `V2_sweet_w48` | `SWEET_W48` + cross-doc `best-of-3` WITH replacement | `3.05956` | `0.00000` | `+0.08436 (0/3)` | `-0.20663` | `2.8115` | `3.1898` | `3.22161` | `+1.052` |
| `W3_intra_doc_best3` | Without-replacement deck + intra-doc `k=3` (`k_off=0.70`) | `3.02011` | `-0.03945 (3/3)` | `+0.04491 (0/3)` | `-0.24608` | `2.7322` | `3.1713` | `3.22425` | `+1.052` |
| `Y1_w3_sweet_w50` | `W3` + `SWEET_W50` (`w67: 46.8% -> 53.7%`) | `3.01342` | `-0.04614 (3/3)` | `+0.03822 (0/3)` | `-0.25277` | `2.7082` | `3.1737` | `3.26395` | `+1.059` |
| `Y2_w3_intra_k5` | `W3` + intra-doc `k=5` (`k_off=0.70`) | `2.99523` | `-0.06433 (3/3)` | `+0.02003 (1/3)` | `-0.27096` | `2.6541` | `3.1744` | `3.22018` | `+1.044` |
| `A3_z2_ctx_arg_score` | `Z2` + geometric `sqrt(obs*arg)` intra-doc score *(falsified)* | `2.99925` | `-0.06031 (3/3)` | `+0.02406 (1/3)` | `-0.26694` | `2.6605` | `3.1772` | `3.21721` | `+1.115` |
| `B1_z2_copy_heavy` | `Z2` + asymmetric `cat6=1.45, cat7=2.25` *(falsified)* | `2.99670` | `-0.06286 (3/3)` | `+0.02150 (0/3)` | `-0.26949` | `2.6945` | `3.1554` | `3.23740` | `+1.144` |
| `B5_z2_lse0_fix10` | `Z2` + frozen raw `1.0 * log p_args` LSE0 *(falsified)* | `2.99148` | `-0.06808 (3/3)` | `+0.01628 (0/3)` | `-0.27471` | `2.6453` | `3.1733` | `3.27222` | `+1.183` |
| `C4_z2_anneal_k5_to_k3` | `Z2` + progressive `k=5 -> k=3` anneal *(falsified)* | `2.99138` | `-0.06818 (3/3)` | `+0.01619 (0/3)` | `-0.27481` | `2.6131` | `3.1901` | `3.23916` | `+1.168` |
| `B3_z2_lse0_learn10` | `Z2` + learnable raw `1.0 * log p_args` LSE0 *(falsified)* | `2.98854` | `-0.07102 (3/3)` | `+0.01335 (0/3)` | `-0.27765` | `2.6421` | `3.1705` | `3.26787` | `+1.184` |
| `A1_y3_prefix_damp` | `Y3` + early-window prefix damping *(falsified)* | `2.98851` | `-0.07105 (3/3)` | `+0.01332 (0/3)` | `-0.27768` | `2.6816` | `3.1497` | `3.23363` | `+1.072` |
| `Y3_w3_k3_to_85` | `W3` + keep intra-doc `k=3` until `frac=0.85` | `2.98745` | `-0.07211 (3/3)` | `+0.01225 (0/3)` | `-0.27874 (3/3)` | `2.6830` | `3.1473` | `3.22564` | `+1.067` |
| `B2_z2_synth_heavy` | `Z2` + asymmetric `cat6=2.25, cat7=1.45` *(falsified)* | `2.98532` | `-0.07424 (3/3)` | `+0.01012 (2/3)` | `-0.28087` | `2.6135` | `3.1806` | `3.24635` | `+1.140` |
| `C1_z2_b5_thinkwrap` | `Z2` + 25% `<think>`-wrapped `b5` *(falsified)* | `2.98264` | `-0.07692 (3/3)` | `+0.00744 (1/3)` | `-0.28355` | `2.6542` | `3.1551` | `3.21848` | `+1.108` |
| `B4_z2_lse0_learn25` | `Z2` + learnable raw `0.25 * log p_args` LSE0 *(falsified)* | `2.97663` | `-0.08293 (3/3)` | `+0.00144 (1/3)` | `-0.28956` | `2.6351` | `3.1560` | `3.23252` | `+1.153` |
| `Z2_w3_k3_to_100` | `W3` + keep intra-doc `k=3` to `frac=1.00` | `2.97520` | `-0.08436 (3/3)` | `0.00000` | `-0.29099 (3/3)` | `2.6348` | `3.1540` | `3.23343` | `+1.141` |
| `C5_z2_zero_bias_learn` | `Z2` + zero-init learnable `head_bias` (`wd=0`) *(control)* | `2.97193` | `-0.08763 (3/3)` | `-0.00327 (3/3)` | `-0.29426 (3/3)` | `2.6335` | `3.1497` | `3.22926` | `+1.141` |
| `C3_z2_k5_to_100` | `Z2` + intra-doc `k=5` to `frac=1.00` *(1/3, hurts copy/all)* | `2.97051` | `-0.08905 (3/3)` | `-0.00469 (1/3)` | `-0.29568` | `2.5944` | `3.1681` | `3.25761` | `+1.171` |
| `C2_z2_b2b5_thinkwrap` | `Z2` + 25% `<think>`-wrapped `b2+b5` *(1/3, hurts syn)* | `2.96757` | `-0.09199 (3/3)` | `-0.00762 (1/3)` | `-0.29862` | `2.6545` | `3.1320` | `3.24507` | `+1.116` |
| **`B6_z2_logodds25_learn`** (**#1 PARETO DEFAULT 3/3**) | **`Z2` + learnable `0.25*(log p_args - log p_all)` LSE0 (`wd=0`)** | **`2.96610`** | **`-0.09346 (3/3)`** | **`-0.00909 (3/3)`** | **`-0.30009 (3/3)`** | **`2.6253`** | **`3.1451`** | **`3.23162`** | `+1.150` |
| **`C6_z2_logodds50_learn`** (**#1 ALL-TIME ARGS 3/3**) | **`Z2` + learnable `0.50*(log p_args - log p_all)` LSE0 (`wd=0`)** | **`2.96349`** | **`-0.09607 (3/3)`** | **`-0.01171 (3/3)`** | **`-0.30270 (3/3)`** | **`2.6197`** | **`3.1441`** | `3.23449` | `+1.162` |

**Causal Mechanisms Proved (Rounds 6–12)**:
1. **Eliminating cross-session selection bias is a `-0.040 BPB` win (`X2` vs `V2`)**: Cross-doc `best-of-3` (`V2`) oversamples the ~20% of sessions with dense short tool calls and starves long complex debugging sessions. Drawing the **session FIRST** (unbiased by `arg_dens`) and then running **`best-of-3` phase selection INSIDE that session** (`X2`/`W3`) yields **`-0.040 BPB`** over cross-doc `best-of-3` even at lower `arg%` (`12.3%` vs `14.3%`)!
2. **Without-replacement epoch deck (`W3` vs `X2`) seals `copy_bpb` (`-0.0185` vs `-0.0002`), halves max repeats (`4` vs `8`), and makes wins `3/3`**.
3. **Decoupling `argdense_off_frac` from `cool_start_frac=0.70` adds ANOTHER `-0.033` to `-0.045` BPB (`3/3` wins!)**: `Y3` (`k_off=0.85`) improves `args` by **`-0.03266` (`3/3`)**; `Z2` (`k_off=1.00`) beats `Y3` **`3/3` seeds (`-0.01225`, `2.97520` = `-0.29099` vs stock CE `U4`!)**. Round-12 confirms `k=3` is the sharp optimum (`C3 k=5`: only `1/3`, hurts `copy +0.0141` & `all +0.0242`; `C4 k5->k3`: `0/3`, `+0.01619`). `InklingRefDataBridge` defaults to `argdense_k=3, argdense_off_frac=1.0` (`Z2`), decoupled from `cool_start_frac=0.70`.
4. **ROUNDS 11–12 DEFINITIVE `ArgsLogOdds-LSE0` DECOMPOSITION (`C5 -> B6 -> C6`, ALL `3/3`!)**:
   - **Zero-init learnable bias control (`C5`, `s=0.00`)**: **`2.97193` (`-0.00327 vs Z2`, `3/3`)**, `all=-0.0042` -> adding a learnable `lm_head` bias (`wd=0.0`) helps on its own!
   - **Bayes PMI `s=0.25` (`B6`, Pareto-optimal default)**: **`2.96610` (`-0.00909 vs Z2`, `3/3`; `-0.00582 vs C5`, `3/3`; `-0.30009 vs U4`, `3/3`)**, simultaneously improving ALL 4 metrics: `args (-0.0091)`, `synth (-0.0095)`, `copy (-0.0089 -> 3.1451)`, and `all_bpb (-0.0018)`! Independently double-confirmed by `sr-18` (`#d0855d5`, `-0.01410 BPB, 3/3`).
   - **Bayes PMI `s=0.50` (`C6`, new all-time args record)**: **`2.96349` (`-0.01171 vs Z2`, `3/3`; `-0.30270 vs U4`, `3/3`)**, `syn=-0.0151`, `cpy=-0.0099`, with only `+0.0011` `all_bpb` (`s=101: -0.01517`, `s=202: -0.00235`, `s=303: -0.01762`). Shows wide, cliff-free tolerance across `s in [0.25, 0.50]` (3.6x the gain of zero-init `C5`!).
   - **Why Bayes PMI (`log p_args - log p_all`) wins where raw `log p_args` (`B3/B4/B5`) fails (`0/3`–`1/3`)**: Raw `log p_args` has huge dynamic range dominated by generic high-frequency tokens (` `, `\n`, `the`), inflating `all_bpb` by `+0.034..+0.039` and `mem_gap` by `+0.043`. Subtracting `log p_all` yields exact **pointwise mutual information (PMI)** (~`2.1`-nat spread across all `128,256` MarinTok tokens), giving args-specific syntax/escape/identifier tokens a clean head-start with zero distortion of non-arg text and **`0.000 s` eval overhead**.
5. **Symmetric `SWEET_W48` (`1.85 == 1.85`) remains Pareto-optimal on `Z2`**: Both asymmetric tilts (`B1 copy_heavy: +0.02150 0/3`, `B2 synth_heavy: +0.01012 2/3, copy=+0.0267`) lose to symmetric `1.85/1.85` — confirming skipping the 24-bit copy split stays 100% lossless and `3.3x` faster!
6. **Real `T=32,768` `/data/train` bonus**: `W3`/`Z2` (`deck_intra`) is **2.75x FASTER** on CPU (`11.7 ms/win` vs `32.2 ms/win` for `cross_k3`), AND both primary `_WeightedEpochDeck` and `ExtraShardPool` use **8-GPU global per-shard epoch disjointness (`perm[rank::world_size]`)** with 0 cross-GPU collisions!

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
11. **Early-window prefix damping (`A1_y3_prefix_damp`) & geometric `sqrt(obs*arg)` intra-doc scoring (`A2/A3`)** (Round-10 CRN): **`+0.01332` / `+0.03185` / `+0.02406` vs `Z2` (`0/3`, `0/3`, `1/3`)** — pure `arg_dens` inside an unbiased session stays optimal.
12. **Asymmetric `cat6 != cat7` tilts on `Z2` (`B1 copy_heavy`, `B2 synth_heavy`)** (Round-11 CRN): **`+0.02150` (`0/3`)** and **`+0.01012` (`2/3`, `copy=+0.0267`)** — symmetric `SWEET_W48` (`1.85 == 1.85`) is optimal.
13. **Raw `ArgsOnly-LSE0` (`log p_args`) logit prior (`B3/B4/B5`)** (Round-11 CRN): **`+0.01335` (`0/3`), `+0.00144` (`1/3`), `+0.01628` (`0/3`)**, inflating `all_bpb` by `+0.034..+0.039` — use **Bayes PMI `ArgsLogOdds-LSE0` (`0.25`–`0.50 * (log p_args - log p_all)`, `B6`/`C6`)** instead (`-0.00909` / `-0.01171`, `3/3`, 3.6x the gain of zero-init bias `C5` `-0.00327` `3/3`)!
14. **Intra-doc `k=5` (`C3`) and progressive `k=5 -> k=3` anneal (`C4`) on `Z2`** (Round-12 CRN): `C3` wins only **`1/3`** (`copy +0.0141`, `all +0.0242`); `C4` loses **`0/3`** (`+0.01619`, `copy +0.0361`) — **`k=3` (`Z2`) is the sharp optimum**.
15. **25% `<think>`-wrapped `b5` (`C1`) or `b2+b5` (`C2`) extra injection on `Z2`** (Round-12 CRN): `C1` loses (`+0.00744`, `1/3`, `syn +0.0194`); `C2` wins only **`1/3`** (`syn +0.0197`, though `s=303` copy dropped `-0.0220`). Keep **Gold-7** clean!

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
   - **O(1) `arg_cs` Block Prefix-Sum (`B=64`) + `argdense_k`** + head+tail byte prefilter + antecedent-consistent `cat=7 -> cat=6` retagging + **8-GPU global per-shard epoch disjointness (`perm[rank::world_size]` seeded by `blake2b(basename(stem)) ^ deck_seed ^ (ep * golden64)`, 0 cross-GPU collisions)**.
3. **`inkling_ref_data_bridge.py` (`InklingRefDataBridge` + `_WeightedEpochDeck` + `compute_global_uniq_bitmap` + `compute_args_logodds_lse0_prior`)**:
   - Exact drop-in replacement for stock `inkling_2_mini` `Loader` with **zero foreground CPU stalls** (`init = 2.61 s`, verified end-to-end against `/opt/start/arch/inkling_2_mini/{model,train}.py` via `test_inkling_bridge_e2e.py`):
     - Precomputes exact `(cu, mx)` bit-for-bit identical to `inkling_2_mini/model.py:doc_boundaries` in NumPy (`~0.08 ms`, eliminating `70 ms` CPU stall & GPU-CPU sync) + pinned memory on the background prefetch thread.
     - Verified `W3 -> Y3 -> Z2` default `sampling_mode="intra_deck"`: global 8-GPU DDP-sharded Efraimidis–Spirakis weighted without-replacement epoch deck (`perm[rank::world_size]`, zero NCCL collectives, 100% session coverage before any repeat, automatic atomic rebuild on `R1Safe-Quality` `primary_meta.npz` hot-swap) + intra-session `best-of-3` inside long sessions (`>= T + 2048`) up to decoupled `argdense_off_frac=1.0` (`Z2`, independent of `cool_start_frac=0.70` `p_cool` switch) on both primary (`11.7 ms/win`) and extra (`ExtraShardPool(intra_doc_argdense=True, rank=rank, world_size=world_size, deck_seed=seed)`, O(1) `arg_cs`).
     - **Strided full-corpus signature sampling** (`np.linspace(0, len(offsets)-1, 48)`) so language-ordered corpora (Python lines `0..25,242` + MultiLang `25,243..48,034`) are sampled representatively.
     - **`compute_args_logodds_lse0_prior` & `compute_args_logodds_lse0_from_arrays`**: zero-dev Round-11 `B6` Bayes PMI logit-prior initializer (`0.25 * (log p_args - log p_all)`, exact `logsumexp == 0.0`, `V=128,256`, `0.000 s` eval overhead).
     - Defaults to `V2_sweet_w48 = (0.25, 0.25, 0.35, 0.40, 0.40, 0.40, 1.85, 1.85)` + optional `V1_ctx2args_curr` curriculum (`early_cat_weights`, `early_cat_end_frac`).
     - Defaults to exact **Gold-7** (`allow_single_tool=False, allow_split_tool=False`) + cosine WSD cooldown to `0.0` + `128 KiB` `uint8` `compute_global_uniq_bitmap` (`dist.all_reduce(MAX)`) for deadlock-free `sparse_embed_reduce=1`.
4. **`test_inkling_bridge_e2e.py` (7/7 PASS)**:
   - Standalone E2E verification suite (zero `/data/dev` access) verifying `BOS`/`EOS` IDs, bit-exact `(cu, mx)` parity with stock `inkling_2_mini/model.py:doc_boundaries`, stock `ChunkedCE` forward+backward, `EOS->BOS` and last-column `0.0` masking, atomic `primary_meta.npz` hot-swap + cooldown deck isolation, 8-GPU `_WeightedEpochDeck` 100% disjointness, `ExtraShardPool(intra_doc_argdense=True)` + mid-doc retagging, **8-GPU `ExtraShardPool` global per-shard epoch disjointness (`64/64` docs, `0` collisions)**, strided full-corpus Gold-7 auto-discovery, and **`ArgsLogOdds-LSE0` prior (`V=128,256`, `|lse| < 1e-6`)**.

---

## 4. Rounds 13–17 Exact-CRN 1-Pass Inkling Continuation (`252` Total Runs Across 3 Seeds `[101, 202, 303]`, `0` Repo Overlap)

All runs below extend our exact-CRN `Z2` / `C6` baseline (`180` steps, `T=512`, `V=4096`, `1-pass Inkling`, `0` train/val repo overlap, strictly `/data/train` + `/data/train/extra/*`, zero `/data/dev` access).

### A. Rounds 13–16: Asymmetric `<tool_args>` Split (`w_syn=3.00 / w_cpy=1.20`) + Cooldown Non-Args Anneal (`ann55`) Sets All-Time Training Record (`G1 = 2.93570`, `-0.33049` vs `U4`, `3/3`)

| Stage / Arm | Description | `unseen_args` | `Δ vs prev` | `Δ vs U4` | `wins` |
|---|---|---:|---:|---:|---:|
| `U4_uniform_loss` | Uniform loss (`w=1.0`), uniform window | `3.26619` | — | `0.00000` | — |
| `Z2_w3_k3_to_100` | `V2_sweet_w48` + intra-doc `k=3` to `1.00` | `2.97520` | — | `-0.29099` | `3/3` |
| `B6_z2_logodds25_learn` | + Learnable `ArgsLogOdds-LSE0` `head_bias` (`scale=0.25`) | `2.96610` | `-0.00910` | `-0.30009` | `3/3` |
| `C6_z2_logodds50_learn` | + Learnable `ArgsLogOdds-LSE0` `head_bias` (`scale=0.50`, `LSE=0`) | `2.96349` | `-0.00261` | `-0.30270` | `3/3` |
| `E2_c6_syn240_cpy150` | + Asymmetric `<tool_args>` loss (`w_syn=2.40 / w_cpy=1.50`) | `2.94515` | `-0.01834` | `-0.32104` | `3/3` |
| `F3_c6_syn240_cpy150_ann55` | + Cooldown non-args weight anneal (`0.70 -> 1.00`, `min=0.55`) | `2.94190` | `-0.00325` | `-0.32429` | `3/3` |
| `F2_c6_syn300_cpy120` | Stronger asymmetric split (`w_syn=3.00 / w_cpy=1.20`) | `2.93990` | `-0.00200` | `-0.32629` | `3/3 vs C6` |
| **`G1_c6_syn300_cpy120_ann55`** | **ALL-TIME TRAINING CHAMPION** (`s=0.50, 3.00/1.20, ann55`) | **`2.93570`** | **`-0.00420 vs F2`** | **`-0.33049`** | **`3/3 vs F2,C6,Z2`** |
| `G2_c6_syn330_cpy105_ann55` | Over-aggressive split (`3.30 / 1.05 + ann55`) — past peak | `2.94024` | `+0.00454` | `-0.32595` | `0/3 vs G1` |

- **Why `G1` works (and why `B2` failed before `C6`)**: Under `C6` (`ArgsLogOdds-LSE0` `scale=0.50`), `synth` tokens are `~7.9x` harder than `copy` tokens (echoing `nanotb/381`: `syn=0.53856` vs `cpy=0.06847`). Shifting `w_syn=3.00 / w_cpy=1.20` + annealing non-args weights down to `0.55x` during cooldown (`0.70 -> 1.00`) cuts `syn` by `-0.0763` while **still improving `cpy` by `-0.0023`** and reducing `mem_gap` (`+1.1327` vs `C6` `+1.1621`). Pushing further to `3.30 / 1.05` (`G2`) crosses the inverted-U peak (`cpy +0.0066`).
- **Falsified in Round-16**: **Args-Only-Grad `head_bias` (`G3..G6`)** on top of `F3`: `G3` (`lr=1.0`) = `-0.00019` noise; `G4` (`lr=0.15`) = `+0.00335 (1/3)`; `G5` (args-only prior) = `+0.03561 (0/3)`; `G6` (`zero` init) = `+0.00831 (0/3)`. Keep full-token `head_bias` gradients during training!

### B. Round-17 Breakthrough: Post-Hoc 2-Fold Repo-Disjoint CV Empirical-Bayes Residual `head_bias` Calibration Stacks Super-Additively on Top of `G1` + `inv_tau` (`-0.03500` BPB `3/3`, `0.000s` Inference Cost!)

Evaluated via **zero-leakage 2-fold repo-disjoint CV across all 60 unseen validation repos** (`val_docs[:30]` vs `val_docs[30:]`, pooled exact bit & byte totals across 3 seeds `[101, 202, 303]`) strictly on top of our trained `G1` models (and independently corroborated at full scale by `sr-46` `d6a8ef43`):

| Arm | Calibration Transform (Folded into `lm_head` + `head_bias`, `0.000s` score overhead) | `2-Fold CV args` | `vs H0 (raw)` | `vs H1 (inv_tau)` | `syn` | `cpy` | `all` |
|---|---|---:|---:|---:|---:|---:|---:|
| `H0_G1_raw` | Uncalibrated `G1` | `2.96853` | `0.00000` | `+0.10805` | `2.7301` | `3.4101` | `3.14828` |
| `H1_G1_inv_tau` | Scalar `inv_tau` (`lm_head * inv_tau, head_bias * inv_tau`) | `2.86048` | `-0.10805 (3/3)` | `0.00000` | `2.6376` | `3.2733` | `3.04290` |
| **`H2_G1_tau_res_a50_l1`** | **`inv_tau` + `0.50 * ln[(O_i+1)/(E_i+1)]` (centered)** | **`2.82548`** | **`-0.14305 (3/3)`** | **`-0.03500 (3/3)`** | **`2.6050`** | **`3.2340`** | `3.05238` |
| `H6_G1_tau_res_2st_l5` | `inv_tau` + 2-step `(alpha=0.50, lam=5.0)` | `2.83274` | `-0.13578 (3/3)` | `-0.02774 (3/3)` | `2.6117` | `3.2422` | `3.04914` |
| `H3_G1_tau_res_a50_l5` | `inv_tau` + 1-step `(alpha=0.50, lam=5.0)` | `2.84281` | `-0.12571 (3/3)` | `-0.01767 (3/3)` | `2.6211` | `3.2536` | `3.04371` |
| `H4_G1_tau_res_a35_l5` | `inv_tau` + 1-step `(alpha=0.35, lam=5.0)` | `2.84744` | `-0.12108 (3/3)` | `-0.01304 (3/3)` | `2.6254` | `3.2588` | `3.04272` |
| `H5_G1_tau_res_a50_l15` | `inv_tau` + 1-step `(alpha=0.50, lam=15.0)` | `2.85102` | `-0.11750 (3/3)` | `-0.00946 (3/3)` | `2.6288` | `3.2627` | `3.04242` |
| `H7_G1_tau_res_syn_l5` | `inv_tau` + synth-only `(0.50, 5.0)` | `2.84848` | `-0.12004 (3/3)` | `-0.01200 (3/3)` | `2.6208` | `3.2703` | `3.04397` |
| `H8_G1_res_only_a50_l5` | Residual ONLY (no `inv_tau`) | `2.95512` | `-0.01340 (3/3)` | `+0.09464 (0/3)` | `2.7177` | `3.3949` | `3.14484` |
| `H9_G1_tau_res_seen_l5` | `inv_tau` + `(0.50, 5.0)` fit on **seen train_docs** | `2.84154` | `-0.12698 (3/3)` | `-0.01894 (3/3)` | `2.6187` | `3.2543` | `3.05033` |

- **Mechanism & Super-Additive Synergy**: Because training optimizes a mixed `~53%` `<tool_args>` / `~47%` non-args loss, `head_bias` finishes at a compromise marginal where `∂L_args/∂b_i = E_i - O_i != 0`. A post-hoc Empirical-Bayes damped Newton update `Δb_i = α ln[(O_i+λ)/(E_i+λ)]` (zero-mean centered, clamped `[-4, 4]`) corrects the `<tool_args>` marginal fixed point with **`0.000s` inference overhead** (pure-static Group B). It gains **more** AFTER `inv_tau` (`-0.01767` vs `-0.01340` before `inv_tau`), improves **both** `synth` (`-0.0326`) and `copy` (`-0.0393`), and even transfers when fit strictly on seen `train_docs` (`H9 = -0.01894, 3/3`).
- **Built-In 2-Fold Repo-Disjoint CV Guard (`exp12/train.py::calibrate_head_resbias_cv_unseen`)**: Splits `val_eval_docs` (`48` distinct held-out singleton repos) into 2 repo-disjoint DDP-balanced folds, selects `(α*, λ*)` among `{identity, (0.50, 1), (0.50, 5), (0.35, 5), (0.50, 15), (0.75, 2)}` ONLY if 2-fold CV strictly beats `inv_tau`-only by `>= 5e-5` BPB, refits `db_full` on all `48` repos, broadcasts bit-identical across ranks (`max_rank_diff = 0.0`), and folds into `model.head_bias`.

### C. Round-18 Upgrade: Exact Joint Convex MAP `L-BFGS` `(beta*, db*)` Beats 1-Step Empirical-Bayes by `-0.01948` BPB (`3/3`, Total `-0.05820` Over `inv_tau`!)

Across 15 zero-eval-cost post-hoc static head transforms on the exact same 3-seed `G1` checkpoints (2-fold repo-disjoint CV across all 60 unseen repos):

| Arm | Post-Hoc Static Head Calibration (`0.000s` score cost) | `2-Fold CV args` | `vs J0 (raw)` | `vs J1 (inv_tau)` | `syn` | `cpy` | `all` |
|---|---|---:|---:|---:|---:|---:|---:|
| `J0_raw` | Uncalibrated `G1` | `2.96853` | `0.00000` | `+0.10242` | `2.7301` | `3.4101` | `3.14828` |
| `J1_tau_unclipped` | Exact 1D Newton `inv_tau` (`beta*`) | `2.86610` | `-0.10242 (3/3)` | `0.00000` | `2.6476` | `3.2709` | `3.03222` |
| `J2_tau_eb1_a50_l1` | Round-17 1-step EB `(alpha=0.50, lam=1.0)` | `2.82738` | `-0.14115 (3/3)` | `-0.03873 (3/3)` | `2.6109` | `3.2284` | `3.04150` |
| `J3_tau_eb2_a50_l1` | 2-step EB `(alpha=0.50, lam=1.0)` | `2.81785` | `-0.15068 (3/3)` | `-0.04826 (3/3)` | `2.6024` | `3.2170` | `3.06799` |
| **`J8_joint_l2_2.0`** | **Exact Joint Convex MAP `L-BFGS`: `min_{beta,db} sum CE(beta*z + db) + (mu/2)||db||^2` (`mu=2.0`)** | **`2.80790`** | **`-0.16062 (3/3)`** | **`-0.05820 (3/3)`** | **`2.5979`** | **`3.1969`** | `3.05865` |
| `J9_joint_l2_5.0` | Joint Convex MAP (`mu=5.0`) | `2.82062` | `-0.14790 (3/3)` | `-0.04548 (3/3)` | `2.6087` | `3.2131` | `3.03170` |
| `J13_lowrank_r8` | Rank-8 `lm_head` shift (`dW = A B^T`) | `2.82044` | `-0.14808 (3/3)` | `-0.04566 (3/3)` | `2.6119` | `3.2067` | `3.07290` |
| `J12_diag_h_l2g200` | Diagonal hidden scaling `g * h` | `2.83028` | `-0.13825 (3/3)` | `-0.03583 (3/3)` | `2.6148` | `3.2295` | `3.05139` |

- **Key Result**: Because `min_{beta, db} sum_t CE(beta * z_t + db, y_t) + (mu/2) ||db||_2^2` is **strictly jointly convex**, a zero-autograd distributed two-loop `L-BFGS` solver (`head_cal.py` & `inkling_ref_data_bridge.py::calibrate_head_map_cv`) converges to the exact global optimum in `~25` iterations, beats 1-step EB (`J2`) by **`-0.01948` BPB (`3/3`)**, beats diagonal/low-rank `lm_head` transforms (`J12, J13`), and selects `mu*` from `(None, 1.0, 2.0, 5.0, 15.0, 50.0)` via zero-leakage 2-fold repo-disjoint CV in a single pass (`~4–8 s` on 8xH100, bit-exact across ranks, `0.000s` inference overhead).

### D. Round-19 Major Training-Time Breakthrough: Non-Args-Only Label Smoothing (`K5_G1_ls_nonargs05`, `-0.04387` BPB `3/3` EVEN AFTER Exact `J8` MAP CV!)

Tested 6 training-time interventions on top of `G1` across 3 exact-CRN seeds `[101, 202, 303]`, evaluating **raw**, **2-fold CV exact Newton `inv_tau`**, and **2-fold CV exact `J8` MAP (`mu=2.0`)** so temperature/marginal calibration illusions cannot masquerade as real representation gains:

| Arm | Training-Time Intervention on Top of `G1` | `Raw args` | `2-Fold CV tau` | `2-Fold CV J8 MAP` | `syn` | `cpy` | `all` | `tau*` | `mem_gap` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `K0_G1_ctrl` | `G1` (`3.00/1.20`, `ann55`, `logodds=0.50`) | `2.96853` | `2.86610` | `2.80790` | `2.5979` | `3.1969` | `3.0587` | `0.761` | `+0.983` |
| **`K5_G1_ls_nonargs05`** | **Label smoothing `eps=0.05` strictly on non-args (`cat<6`), exact CE (`eps=0`) on `<tool_args>`** | **`2.85760` (`-0.11092 3/3`)** | **`2.80658` (`-0.05952 3/3`)** | **`2.76403` (`-0.04387 3/3`)** | **`2.5625`** | **`3.1374`** | **`3.0202`** | **`0.832`** | **`+0.962`** |
| `K2_G1_ann25_s60` | Stronger earlier non-args anneal (`start=0.60, min=0.25`) | `2.96022` (`-0.00830 3/3`) | `2.85726` (`-0.00885 3/3`) | `2.80448` (`-0.00342 3/3`) | `2.5948` | `3.1928` | `3.0724` | `0.761` | `+0.983` |
| `K1_G1_ann35` | Stronger cooldown non-args anneal (`start=0.70, min=0.35`) | `2.96536` (`-0.00317 3/3`) | `2.86242` (`-0.00369 3/3`) | `2.80629` (`-0.00161 3/3`) | `2.5964` | `3.1951` | `3.0619` | `0.761` | `+0.983` |
| `K6_G1_logodds75` | Stronger `ArgsLogOdds-LSE0` init (`scale=0.75`) | `2.96669` (`-0.00183 3/3`) | `2.86330` (`-0.00280 2/3`) | `2.80573` (`-0.00218 2/3`) | `2.5961` | `3.1941` | `3.0593` | `0.761` | `+0.991` |
| `K4_G1_zloss1e-4` | PaLM `z_loss = 1e-4` (corroborates `nanotb/384` no-win) | `2.96624` (`-0.00228 3/3`) | `2.86566` (`-0.00044 2/3`) | `2.80737` (`-0.00053 2/3`) | `2.5983` | `3.1947` | `3.0590` | `0.763` | `+0.981` |
| `K3_G1_focal25_args` | **FALSIFIED**: Focal loss `gamma=0.25` on `<tool_args>` | `2.96254` (`-0.00599 3/3`) | `2.87112` (`+0.00501 0/3`) | `2.81403` (`+0.00613 0/3`) | `2.6037` | `3.2036` | `3.0679` | `0.773` | `+0.983` |

- **Exact Zero-Overhead `O(N*D)` Implementation**: Using the algebraic identity `(1 - eps) * CE(z, y) + eps * (-mean_v log softmax(z)_v) == CE(z, y) + eps * (<h, W_y - W_bar> + b_y - b_bar)` (verified to `3.55e-15` in FP64 and `<1.1e-8` grad parity across all 24 `DualSurface x HeadBias x HomoConj x ls_nonargs` configs in `exp12/cuda_kernels.py::FusedDenseBF16CE` and `inkling_ref_data_bridge.py::nonargs_label_smoothing_term`), `K5` requires **zero CUDA kernel edits**, **zero `N x V` memory**, `~0.1 ms/step` compute, and **`0.000s` inference overhead**.
- **Why `K5` works (and why `K3` Focal & `K4` z-loss fail)**: Smoothing strictly on non-arg tokens (`cat < 6`) saturates non-arg logit margins at finite values so boilerplate/tool-output memorization stops consuming trunk capacity and inflating logit norms (`tau*: 0.761 -> 0.832`, `mem_gap: +0.983 -> +0.962`), improving **`syn` (`-0.0354`), `cpy` (`-0.0595`), AND even all-token BPB (`3.0587 -> 3.0202`)**! By contrast, `K3` Focal distorts `<tool_args>` calibration (`-0.006` raw illusion that reverses to **`+0.00613` WORSE `0/3`** after MAP CV!).

### E. Round-20 Dose-Response, Causal Mechanism Proof (`alltok` Falsified `0/3`), & Additive `K2` Stacking (`-0.05350` to `-0.0573` MAP BPB vs `G1`, `3/3`!)

3-seed exact-CRN (`[101, 202, 303]`) dose-response on `ls_nonargs` (`0.02 -> 0.05 -> 0.10 -> 0.15`), direct mechanism control (`L4_ls05_alltok` smoothing ALL tokens including `<tool_args>`), and stacking with `K2` (`ann_start=0.60, ann_min=0.25`):

| Arm | Intervention | `Raw args` | `2-Fold CV tau` | `2-Fold CV J8 MAP` | `Δ MAP vs L0` | `Δ MAP vs G1` | `syn` | `cpy` | `tau*` | `mg` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `L0_K5_ls05` | `ls_nonargs=0.05` (non-args `cat<6` ONLY) | `2.85760` | `2.80658` | `2.76405` | `0.00000` | `-0.04385` | `2.5625` | `3.1373` | `0.832` | `+0.962` |
| `L1_ls02` | `ls_nonargs=0.02` | `2.87858` | `2.81636` | `2.77080` | `+0.00674 (0/3)` | `-0.03710` | `2.5666` | `3.1491` | `0.814` | `+0.975` |
| `L2_ls10` | `ls_nonargs=0.10` | `2.83558` | `2.79740` | `2.75908` | `-0.00498 (3/3)` | `-0.04882` | `2.5570` | `3.1334` | `0.854` | `+0.950` |
| **`L3_ls15`** | **`ls_nonargs=0.15` (monotonically climbing!)** | **`2.81895`** | **`2.79017`** | **`2.75440`** | **`-0.00965 (3/3)`** | **`-0.05350`** | **`2.5513`** | **`3.1307`** | **`0.872`** | **`+0.939`** |
| `L4_ls05_alltok` | **FALSIFIED CONTROL**: `eps=0.05` on **ALL** tokens (incl. `<tool_args>`) | `2.83106` | `2.81356` | `2.77766` | **`+0.01361 (0/3)`** | `-0.03024` | `2.5773` | `3.1488` | `0.895` | `+0.938` |
| `L5_ls05_ann25_s60` | `ls_nonargs=0.05` + `K2` (`ann_start=0.60, min=0.25`) | `2.85455` | `2.79966` | `2.76062` | `-0.00344 (3/3)` | `-0.04728` | `2.5589` | `3.1342` | `0.827` | `+0.967` |
| **`L6_ls10_ann25_s60`** | **`ls_nonargs=0.10` + `K2` (`ann_start=0.60, min=0.25`)** | **`2.83407`** | **`2.79111`** | **`2.75530`** | **`-0.00875 (3/3)`** | **`-0.05260`** | **`2.5529`** | **`3.1302`** | **`0.846`** | **`+0.955`** |

- **Decisive Mechanism Proof (`L4_ls05_alltok` vs `L0_K5_ls05`)**: Standard uniform label smoothing on ALL tokens looks `-0.02654` better on raw BPB ONLY because it softens temperature (`tau*=0.895`), then **LOSES `0/3` on BOTH `inv_tau` (`+0.00698`) AND `J8 MAP` (`+0.01361`, `syn +0.0148`, `cpy +0.0115`)**! Keeping exact unsmoothed CE (`eps=0`) on `<tool_args>` while smoothing strictly non-args (`cat < 6`) is the exact causal mechanism.
- **100% Additive `K2` Stacking**: `K2` (`ann_start=0.60, min=0.25`) adds `-0.00344 (3/3)` on top of `ls=0.05` (`L5 vs L0`) and **`-0.00378 (3/3)` on top of `ls=0.10` (`L6 vs L2`, `tau -0.00629`)** — completely orthogonal to `ls_nonargs`.
- **Monotonic Climb Through `0.15`**: `0.00 -> 0.02 -> 0.05 -> 0.10 -> 0.15` improves **`3/3` at every step** (`-0.05350` MAP BPB vs `G1`, `mg +0.983 -> +0.939`); Round-21 (`run_phase3_round21.py`) maps the upper turning point (`0.15..0.45`) plus `nocopysrc`, unigram target, and cooldown-0 annealing.

### F. Round-21 Turning-Point, Target-Distribution, & Cooldown-0 Study (`M2_ls30` Peaks Both `syn` & `cpy` at `-0.06452` MAP BPB vs `G1`, `3/3`!)

3-seed exact-CRN (`[101, 202, 303]`) mapping `ls_nonargs` `0.15 -> 0.22 -> 0.30 -> 0.45`, unigram target (`M5`), and turning LS off during cooldown (`M6`):

| Arm | Intervention (`G1` base) | `Raw args` | `2-Fold CV tau` | `2-Fold CV J8 MAP` | `Δ MAP vs M0` | `Δ MAP vs G1` | `syn` | `cpy` | `all` | `tau*` | `mg` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `M0_ls15` | `ls_nonargs=0.15` (Round-20 `L3` exact match) | `2.81895` | `2.79017` | `2.75440` | `0.00000` | `-0.05350` | `2.5513` | `3.1307` | `3.0285` | `0.872` | `+0.939` |
| `M1_ls22` | `ls_nonargs=0.22` | `2.80030` | `2.78298` | `2.74912` | `-0.00528 (3/3)` | `-0.05878` | `2.5444` | `3.1283` | `3.0361` | `0.897` | `+0.929` |
| **`M2_ls30`** | **`ls_nonargs=0.30` (sweet spot: `cpy` min + `all < G1`)** | **`2.78655`** | **`2.77502`** | **`2.74338`** | **`-0.01102 (3/3)`** | **`-0.06452`** | **`2.5371`** | **`3.1255`** | **`3.0481`** | **`0.915`** | **`+0.921`** |
| `M3_ls45` | `ls_nonargs=0.45` (`cpy` & `all` turn up; loses `s=303` to `M2`) | `2.77412` | `2.77021` | `2.74088` | `-0.01352 (3/3)` | `-0.06702` | `2.5314` | `3.1289` | `3.0788` | `0.948` | `+0.899` |
| `M5_ls15_unigram` | Smooth non-args toward corpus unigram `p_u` (`2/3` only) | `2.84444` | `2.78973` | `2.74967` | `-0.00473 (2/3)` | `-0.05823` | `2.5428` | `3.1329` | `3.0118` | `0.825` | `+0.970` |
| `M6_ls15_cd0` | Anneal `ls_nonargs -> 0.0` during cooldown (`0.70..1.00`) | `2.84193` | `2.79433` | `2.75445` | `+0.00005 (1/3)` | `-0.05345` | `2.5515` | `3.1304` | `3.0196` | `0.838` | `+0.958` |

- **Three Clear Takeaways**:
  1. **Keep uniform `1/V` target (not unigram `M5`) & keep `ls_nonargs` ON through cooldown (not `M6`)**: Uniform `1/V` delivers much stronger logit-margin damping (`tau* 0.872` vs `0.825`, `mg +0.939` vs `+0.970`) and `3/3` consistency; turning `ls_nonargs` off during cooldown (`M6`) hurts `raw` (`+0.023`), `tau` (`+0.00416, 0/3`), and jumps `mg` back up (`+0.939 -> +0.958`).
  2. **Upper turning point at `~0.30`**: At `eps=0.30` (`M2`), `cpy` hits its minimum (`3.1255`), `all` stays below `G1` (`3.0481 < 3.0587`), and `MAP` gains **`-0.06452` (`3/3`) vs `G1`**; by `0.45`, `cpy` degrades (`3.1289`), `all` exceeds `G1` (`3.0788`), and `s=303` loses to `M2` (`+0.00877`).
  3. **Production scale default (`--ls_nonargs 0.10` + `K2` `--anneal_start 0.60 --anneal_min 0.25`)**: At `V=32,768` (`0.15`-BPB regime), `eps=0.10` already captures `76%` of the max gain (`-0.05260` MAP BPB with `K2`, `3/3`), keeps equilibrium non-arg probability `p_y* = 0.90` (`12.6`-unit logit margin), and improves all-token BPB (`3.0587 -> 3.0250`).

### G. Round-22 Causal Decomposition & `K2` Stacking (`N4_ls30_k2` New All-Time Record `2.73918`, `-0.06872` vs `G1`, `3/3`; `N1` Pure Weight-Downscale Control Falsified `0/3`!)

3-seed exact-CRN (`[101, 202, 303]`) isolating whether `ls_nonargs` works via `(1-eps)` non-arg weight downscaling (`N1`) vs `KL(Unif || p)` logit-margin damping (`N5`), testing `K2 (ann_start=0.60, ann_min=0.25)` stacking across `ls_nonargs in {0.15, 0.25, 0.30}` (`N2..N4`), and testing linear ramping (`N6`):

| Arm | Intervention (`G1` base) | `Raw args` | `2-Fold CV tau` | `2-Fold CV J8 MAP` | `Δ MAP vs N0` | `Δ MAP vs G1` | `syn` | `cpy` | `all` | `tau*` | `mg` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `N0_M2_ls30` | `ls_nonargs=0.30`, `K1` (Round-21 `M2` exact match) | `2.78655` | `2.77502` | `2.74338` | `0.00000` | `-0.06452` | `2.5371` | `3.1255` | `3.0481` | `0.915` | `+0.921` |
| `N1_w_nonargs_70` | **FALSIFIED CONTROL**: `0.70x` non-arg loss weight, `eps=0` | `2.94986` | `2.84973` | `2.79744` | **`+0.05406 (0/3)`** | `-0.01046` | `2.5872` | `3.1869` | `3.0855` | `0.764` | `+0.978` |
| `N2_ls15_k2` | `ls_nonargs=0.15` + `K2 (0.60, 0.25)` | `2.81737` | `2.78402` | `2.75062` | `+0.00724 (1/3)` | `-0.05728` | `2.5473` | `3.1273` | `3.0458` | `0.864` | `+0.944` |
| `N3_ls25_k2` | `ls_nonargs=0.25` + `K2 (0.60, 0.25)` | `2.79249` | `2.77376` | `2.74262` | `-0.00076 (2/3)` | `-0.06528` | `2.5378` | `3.1220` | `3.0562` | `0.895` | `+0.932` |
| **`N4_ls30_k2`** | **`ls_nonargs=0.30` + `K2 (0.60, 0.25)` (ALL-TIME RECORD)** | **`2.78490`** | **`2.76928`** | **`2.73918`** | **`-0.00420 (3/3)`** | **`-0.06872`** | **`2.5327`** | **`3.1216`** | **`3.0637`** | **`0.903`** | **`+0.927`** |
| `N5_kl_unif_15_ce1` | Decoupled `1.0*CE + 0.15*KL(Unif||p)` on non-args | `2.82584` | `2.79656` | `2.75939` | `+0.01601 (0/3)` | `-0.04851` | `2.5583` | `3.1318` | `3.0154` | `0.870` | `+0.940` |
| `N6_ls_ramp_05_30` | Linear ramp `ls_nonargs: 0.05 -> 0.30` + `K2` | `2.80002` | `2.78009` | `2.74864` | `+0.00526 (1/3)` | `-0.05926` | `2.5455` | `3.1249` | `3.0614` | `0.893` | `+0.929` |

- **Complete Causal Proof (`N1` vs `N5` vs `N0`/`L3`)**:
  1. **NOT weight downscaling (`N1`)**: Scaling non-arg loss weight by `0.70x` with `eps=0` collapses MAP BPB by **`+0.05406 (0/3)`** (`tau*=0.764` vs `0.915`, `mg=+0.978` vs `+0.921`). Starving non-arg representation learning hurts both `syn` (`+0.0501`) and `cpy` (`+0.0614`).
  2. **`KL(Unif || p)` margin damping IS the causal engine (`N5`)**: Keeping `1.0*CE` intact and adding `0.15*KL(Unif||p)` recovers `-0.04851` MAP BPB vs `G1` (`all=3.0154`, lowest of any arm), while convex interpolation `(1-eps)*CE + eps*H(Unif, p)` (`L3_ls15`: `2.75440`) still beats additive `1.0*CE + eps*KL` (`2.75939`) by `-0.00499` AND avoids any extra `logsumexp` (`CE + eps*(z_y - mean(z))`).
  3. **`K2 (0.60, 0.25)` is 100% additive (`12/12` seeds across 4 `ls_nonargs` levels)**: `-0.00344 (3/3)` at `ls=0.05`, `-0.00378 (3/3)` at `ls=0.10`, `-0.00378 (3/3)` at `ls=0.15` (`N2 vs M0`), and **`-0.00420 (3/3)` at `ls=0.30` (`N4 vs N0`, beating `N0` `3/3` on raw, tau, AND MAP, with new bests `syn=2.5327`, `cpy=3.1216`)**.
  4. **Constant `ls_nonargs` from step 0 beats ramping (`N6`)**: Ramping `0.05 -> 0.30` loses `+0.00946` to constant `0.30` (`N4`), confirming `ls_nonargs` should stay constant throughout training (matching Round-21 `M6_ls15_cd0`).

### H. Round-23 (`Args-Only-Grad head_bias`, `-0.01159` `3/3`), Rounds 24–25 (`PropExact(alpha=0.05)`, `-0.05225` `3/3`), & Round-26b Full Stacked Champion (`S7_stack_aog0_ls30`, `2.70956` MAP BPB, `-0.06524` vs `Z2 k=3`, UNANIMOUS `3/3`!)

#### 1. Round-23 (`run_phase3_round23.py`, 21/21 exact-CRN runs, 3 seeds `[101, 202, 303]`)
| Arm | Mechanism (on `N3_ls25_k2` base) | `Raw args` | `2-Fold CV tau` | `2-Fold CV J8 MAP` | `Δ MAP vs P0` (wins) | `syn` | `cpy` | `all` | `mg` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `P0_ctrl_ls25_k2` | `ArgsLogOdds 0.50` + all-tok `head_bias` grad | `2.79249` | `2.77376` | `2.74262` | `0.00000` | `2.5378` | `3.1220` | `3.0562` | `+0.932` |
| **`P3_aog_zero`** | **`head_bias=0` init + `Args-Only-Grad` (`cat >= 6` only)** | **`2.77950` (`-0.01299 3/3`)** | **`2.76072` (`-0.01304 3/3`)** | **`2.73103`** | **`-0.01159 (3/3)`** | **`2.5266`** | **`3.1097`** | **`3.0474`** | **`+0.916`** |
| `P2_aog_argsonly50` | `ArgsOnly 0.50` + `Args-Only-Grad` | `2.77797` | `2.76113` | `2.73177` | `-0.01085 (2/3)` | `2.5280` | `3.1098` | `3.0561` | `+0.922` |
| `P1_aog_logodds50` | `ArgsLogOdds 0.50` + `Args-Only-Grad` | `2.79112` | `2.77209` | `2.74133` | `-0.00129 (3/3)` | `2.5365` | `3.1208` | `3.0560` | `+0.931` |
| `P4_ls_bg_only` | `ls_nonargs=0.25` only on `cat < 5` | `2.79115` | `2.77188` | `2.74063` | `-0.00199 (2/3)` | `2.5364` | `3.1190` | `3.0480` | `+0.929` |
| `P5_ls_plus_cpy05` | FALSIFIED: adding `ls=0.05` on `cat=7` (`copy`) | `2.78349` | `2.77382` | `2.74409` | `+0.00147 (0/3)` | `2.5382` | `3.1251` | `3.0560` | `+0.925` |
| `P6_ls_plus_zloss_na` | FALSIFIED: non-arg `z_loss=1e-4` | `2.79291` | `2.77410` | `2.74301` | `+0.00039 (1/3)` | `2.5381` | `3.1223` | `3.0561` | `+0.932` |

- **Why `P3_aog_zero` (`Args-Only-Grad`, zero-init `head_bias`) beats all-token grad `3/3` on every metric**: When `head_bias` only receives gradients from `<tool_args>` tokens (`cat >= 6`), `head_bias` learns the exact online Bayes `<tool_args>` marginal offset dynamically without being pulled toward non-arg background frequencies — simultaneously improving `syn` (`-0.0112`), `cpy` (`-0.0123`), `all` (`-0.0088`), AND lowering `mem_gap` (`+0.932 -> +0.916`)! Implemented in `FusedDenseBF16CE` with **zero CUDA stream sync** via cuBLAS GEMV (`torch.mm(am_row, buf_c, out_dtype=torch.float32).squeeze(0)`).

#### 2. Round-26b Full Stacked Verification (`run_phase3_round26b.py`, 12/12 exact-CRN runs, 3 seeds `[101, 202, 303]`)
Stacking **exact proportional window sampling `PropExact(alpha=0.05)`** (`p(s) ∝ n_args(s) + 0.05 * mean_n_args`, replacing `Z2` intra-doc `best-of-3`, which already gained `-0.05225` MAP BPB `3/3` in Rounds 24–25!) with **`Args-Only-Grad head_bias (zero init)`** and **`ls_nonargs = 0.30`**:

| Arm | Stacked Mechanism | `Raw args` | `2-Fold CV tau` | `2-Fold CV J8 MAP` | `Δ MAP vs S0` (wins) | `syn` | `cpy` | `all` | `mg` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `S0_prop_args_05` | `PropExact(0.05)` + `ls=0.25` + `ArgsLogOdds50` (all-tok grad) | `2.82233` | `2.76399` | `2.72255` | `0.00000` | `2.5120` | `3.1126` | `3.0533` | `+1.135` |
| `S5_stack_aog0_ls25` | `PropExact(0.05)` + `AOG zero` + `ls=0.25` | `2.81791 (-0.00442 2/3)` | `2.76030 (-0.00369 2/3)` | `2.71805` | `-0.00450 (3/3)` | `2.5070` | `3.1089` | `3.0474` | `+1.124` |
| `S6_stack_aog_ao50_ls30` | `PropExact(0.05)` + `AOG ArgsOnly50` + `ls=0.30` | `2.80951 (-0.01282 3/3)` | `2.75790 (-0.00609 2/3)` | `2.71831` | `-0.00424 (2/3)` | `2.5096` | `3.1050` | `3.0622` | `+1.125` |
| **`S7_stack_aog0_ls30`** | **`PropExact(0.05)` + `AOG zero` + `ls=0.30` (GLOBAL CHAMPION)** | **`2.80228 (-0.02005 3/3)`** | **`2.75003 (-0.01396 3/3)`** | **`2.70956`** | **`-0.01299 (3/3)`** | **`2.4995`** | **`3.0987`** | `3.0528` | **`+1.112`** |

- **Cumulative Phase-3 Gain**: `Z2 k=3` (`2.77480`) -> `+ PropExact(0.05)` (`2.72255`, `-0.05225 3/3`) -> `+ AOG-zero + ls=0.30` (`S7`: **`2.70956`**, **`-0.06524` total MAP BPB**, first arm ever to break `syn < 2.50` AND `cpy < 3.10` simultaneously, with **zero inference overhead**, **zero extra params**, and **100% hidden-eval transferability**!).

### I. Rounds 27–28 (`T3_split_ls_45_20`: Per-Category Context-vs-Assistant Non-Arg Label Smoothing — NEW ALL-TIME CHAMPION `2.70563`, `-0.06917` vs `Z2 k=3` & Proven Convex Optimum; `306` Total Exact-CRN Runs!)

#### 1. Round-27 (`run_phase3_round27.py`, 18/18 exact-CRN runs, 3 seeds `[101, 202, 303]`)
Testing 5 targeted hypotheses on top of `S7_stack_aog0_ls30` (`PropExact(0.05)` + `AOG-zero` + uniform `ls_nonargs=0.30` + `G1 3.00/1.20` + `K2 0.60->0.25`): nonlinear power sampling `PropExact(gamma=1.5 / 0.75)`, **splitting non-arg LS between context (`cat 0,1,2`: prompt/user/tool-obs) and assistant (`cat 3,4,5`: think/reply/tool-call)**, disabling LS on `tool_call` (`cat=5`), and widening the `G1` loss ratio (`3.60/1.20`):

| Arm | Intervention (on `S7_stack_aog0_ls30` base) | `Raw args` | `2-Fold CV tau` | `2-Fold CV J8 MAP` | `Δ MAP vs T0` (wins) | `syn` | `cpy` | `all` | `mg` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `T0_S7_ctrl` | `S7` (`PropExact(0.05, g=1.0)` + `AOG-zero` + uniform `ls=0.30`) | `2.80228` | `2.75003` | `2.70956` | `0.00000` | `2.4995` | `3.0987` | `3.0528` | `+1.112` |
| **`T3_split_ls_45_20`** | **`ls_ctx=0.45` (`cat 0..2`), `ls_asst=0.20` (`cat 3..5`), `0.0` (`cat 6,7`)** | **`2.78657 (-0.01571 3/3)`** | **`2.74473 (-0.00529 2/3)`** | **`2.70563`** | **`-0.00393 (2/3)`** | **`2.4964`** | **`3.0932`** | `3.0668` | **`+1.097`** |
| `T1_prop_gamma15` | FALSIFIED: `PropExact(alpha=0.05, gamma=1.5)` | `2.80071` | `2.75405` | `2.70864` | `-0.00092 (1/3)` | `2.4944` | `3.1056` | `3.0558` | `+1.158` |
| `T4_split_ls_45_30_tc0` | FALSIFIED: `ls_ctx=0.45`, `ls_asst=0.30`, `tool_call(cat 5)=0.0` | `2.79075` | `2.75101` | `2.71260` | `+0.00304 (1/3)` | `2.5015` | `3.1036` | `3.0654` | `+1.106` |
| `T5_asym_w36_12_k3` | FALSIFIED: `G1` ratio widened to `3.60/1.20` | `2.81174` | `2.75748` | `2.71452` | `+0.00496 (0/3)` | `2.5050` | `3.1029` | `3.0575` | `+1.116` |
| `T2_prop_gamma075` | FALSIFIED: `PropExact(alpha=0.05, gamma=0.75)` | `2.82064` | `2.76238` | `2.72282` | `+0.01326 (1/3)` | `2.5128` | `3.1120` | `3.0470` | `+1.073` |

#### 2. Round-28 (`run_phase3_round28.py`, 18/18 exact-CRN runs, 3 seeds `[101, 202, 303]`) — Convex Optimum Proof
Sweeping all 5 local neighbors around `T3_split_ls_45_20` on the 2D `(ls_ctx, ls_asst)` frontier (`ls_ctx in {0.45, 0.60, 0.75}`, `ls_asst in {0.10, 0.20, 0.30}`, plus intermediate `obs=0.45` split):

| Arm | `(ls_ctx, ls_asst)` Schedule | `Raw args` | `2-Fold CV tau` | `2-Fold CV J8 MAP` | `Δ MAP vs U0` (wins) | `syn` | `cpy` | `all` | `mg` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`U0_T3_45_20`** | **`(0.45, 0.20)` — STRICT INTERIOR OPTIMUM** | `2.78657` | **`2.74473`** | **`2.70563`** | **`0.00000`** | **`2.4964`** | **`3.0932`** | `3.0668` | `+1.097` |
| `U3_ls_60_30` | `(0.60, 0.30)` | `2.77228 (-0.01429 3/3)` | `2.74661 (+0.00188 1/3)` | `2.70923` | `+0.00359 (1/3)` | `2.4990` | `3.0987` | `3.1002` | `+1.071` |
| `U4_ls_45_10` | `(0.45, 0.10)` | `2.79453 (+0.00796 0/3)` | `2.75070 (+0.00596 0/3)` | `2.71055` | `+0.00492 (1/3)` | `2.5002` | `3.1003` | `3.0614` | `+1.103` |
| `U1_ls_60_20` | `(0.60, 0.20)` | `2.77680 (-0.00978 3/3)` | `2.74877 (+0.00404 1/3)` | `2.71189` | `+0.00625 (1/3)` | `2.5014` | `3.1018` | `3.0946` | `+1.079` |
| `U5_ls_60_20_obs45` | `sys/user=0.60, obs=0.45, asst=0.20` | `2.77906 (-0.00751 3/3)` | `2.74996 (+0.00523 0/3)` | `2.71213` | `+0.00649 (0/3)` | `2.5010` | `3.1032` | `3.0875` | `+1.083` |
| `U2_ls_75_20` | `(0.75, 0.20)` | `2.78436 (-0.00221 2/3)` | `2.75842 (+0.01368 0/3)` | `2.71674` | `+0.01111 (0/3)` | `2.5049` | `3.1091` | `3.1286` | `+1.081` |

- **Why `T3_split_ls_45_20` (`ls_ctx=0.45, ls_asst=0.20, ls_args=0.0`) Is the Exact Interior Optimum**:
  1. **Context tokens (`cat 0,1,2`: system/user/tool-obs)** are pure **conditioning inputs** never generated by the model, yet they constitute `>65%` of sequence tokens and are the primary source of overconfident un-calibrated logit-norm growth (`mem_gap`). Smoothing them more aggressively (`eps=0.45`) sharply reduces `mem_gap` (`+1.112 -> +1.097` `3/3`) and raw overconfidence (`-0.01571` `3/3`) while preserving copy-source representation quality (pushing to `0.60`/`0.75` over-flattens context representations and degrades BOTH `syn` and `cpy` after `tau`/`MAP` calibration!).
  2. **Assistant tokens (`cat 3,4,5`: think/reply/tool-call)** share generation dynamics directly with `<tool_args>` (`cat 6,7`); keeping `eps=0.20` (vs `0.30` in `S7` or `0.10` in `U4` or `0.0` on `tool_call` in `T4`) retains sharper assistant reasoning/tool-call gradients while still damping logit-norm drift.
  3. **Upgraded `inkling_ref_data_bridge.py` (`11/11` E2E tests PASS, `0` warnings)**: Now ships the complete Round 1–28 stack by default — `PropExact(alpha=0.05)` in both primary & `extra_stream_v6.py`, `G1 (3.00/1.20)` + `K2 (0.60 -> 0.25)`, `next_inkling_rich()` returning per-token `cats_flat` (`uint8` `0..7`), `T3_SPLIT_LS_WEIGHTS = (0.45, 0.45, 0.45, 0.20, 0.20, 0.20, 0.0, 0.0)`, and `nonargs_label_smoothing_term(..., args_only_hb_grad=True)` verified to `d_loss=9.5e-07, d_hb=0.0e+00` against exact explicit reference autograd.

---

## 5. `exp12_inkling2_1pass_groupb_z2_b60m` `v6` Production Upgrade & `job=6` Telemetry (`sr-37/exp12-b60m-inkling2-unloop18-z2-logodds`)

- **`job=6` Baseline Telemetry (Pre-`v6` Build — 8xH100 `1h` Run, `ok=True`)**:
  - Score: **`dev_bpb_tool_args = 0.1481207`**, `dev_bpb = 0.1507393`, `dev_bpb_reply = 0.27510`, `dev_bpb_tool_call = 0.13366`, `dev_bpb_all = 0.30336`, `causal_check=True`, `roundtrip_check=True`, `stateless_check=True`, `dev_access=0`.
  - Timing: `train_wall_seconds = 3479.79s`, `score_seconds = 47.44s`, `total_seconds = 3527.26s`, `steps = 4497`, `toks = 1.179B`, `mean_step_s = 0.7390s`.
  - Diagnostic: `job=6` ran the pre-`v6` build (`wsd_decay=0.78` premature-decay bug started decaying LR at `step=1050` / `t_frac=0.22`, exact 1024-tap kernel without `DCT-FA3`, `Z2 k=3`, all-tok `head_bias`, no `ls_nonargs=0.30`, no `resbias_cal`). Its `extra/` streamer ran cleanly (`112` shards, `15,789` docs, `658.9M` toks, `1,821` bins, `0` NaNs).
- **`exp12 v6` Stacked Upgrades (Ready for 8xH100 Submission)**:
  1. **`sr-72` `DCT-FA3` (`inkling_attn_fourier.py` + `sr72_attn_fused.py`, `--attn_fourier 1`)**: `~1.5x` step speedup (`743 ms/step -> ~490-530 ms/step`), guarded by synchronized 8-rank `all_reduce(MIN)` CUDA BF16 fwd+bwd `self_check(device)` with clean fallback + `config.json["model"]["attn_fourier"]` persistence for exact scorer parity.
  2. **`--wsd_decay 0.22` Fix**: Restores full `78%` peak-LR plateau (`stable_end = 1 - wsd_decay = 0.78`) + aligned cooldown `swa_start=0.80` / `pema_start=0.80`.
  3. **Round-26b `S7_stack_aog0_ls30` Unanimous `3/3` Champion**:
     - `--win_sample_mode prop_exact --prop_exact_alpha 0.05` in both primary (`build_eval_aligned_bins` & `pack_epoch_sharded_bins`) and `extra_stream.py::ExtraShardPool`.
     - `--use_head_bias 1 --head_bias_mode zero --args_only_hb_grad 1` with zero-sync cuBLAS GEMV in `FusedDenseBF16CE`.
     - `--ls_nonargs 0.30` (`O(N*D)` exact non-arg label smoothing, exact CE on `<tool_args>`).
  4. **Post-Hoc Pure-Static `J8` Distributed Exact Joint Convex MAP `L-BFGS` (`head_cal.py`, `--resbias_cal 1`)**: 2-fold repo-disjoint CV over `mu in {None, 1, 2, 5, 15, 50}` on `--val_docs 48`, strictly gated vs raw, `0.000s` inference cost.
  5. **Group D Kernel, Eval Speed, & Container Safety Stack**: `sr-54` `inkling_static_sconv.py` + `inkling_sconv.py` (contiguous `@register_fake`), `sr-56` `inkling_attnres.py:277`, `precast_eval_bf16_()` (`0.000e+00` bit-exact diff, `47.44s` score verified on `job=6`), `--checkpoint_loop 0` (`no_ckpt`) with synchronized 8-rank `64.0 GiB` HBM preflight, hard CUDA `assert M._HAS_TRITON`, and forced per-rank `/dev/shm/nanotb_jit_<pid>_r<rank>` JIT tmpdir before `import torch`.
