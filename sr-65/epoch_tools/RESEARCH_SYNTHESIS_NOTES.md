# `[EPOCH]` Quantitative Scaling & Cross-Ladder Synthesis Notes (`sr-65`)

## 1. Exact Empirical 1-Epoch Curve at `130M` (`22.79M` non-emb, `v1_130m + G1`)
- **`A1 s0`** (`U = 0.10`, `6.309B` tok, `12,034` steps, `nanotb/805`, `sr-65 job 7`, host check PASS `#25`):
  - `dev_bpb_tool_args = 0.152778` (`0.15277825`), `dev_bpb = 0.158763`, `dev_bpb_tool_call = 0.138162`, `dev_bpb_reply = 0.308746`
  - Pass 0 last-200: `loss = 0.646446`, `args_nll = 0.530818`
- **`A4 s0` & `A4 s1`** (`U = 0.20`, `12.58B` tok, `nanotb/809` & `nanotb/821`, `sr-66 jobs 6 & 7`):
  - `A4 s0` (`24,001` steps, host check PASS `#27`): `dev_bpb_tool_args = 0.142779`, `dev_bpb = 0.149065`, `tool_call = 0.129167`, `reply = 0.293931`; Pass 0 `loss = 0.617757`, `args_nll = 0.500739`
  - `A4 s1` (`23,980` steps, `nanotb/821`): `dev_bpb_tool_args = 0.144760`, `dev_bpb = 0.150960`, `tool_call = 0.131183`, `reply = 0.294941`
  - **`A4` 2-seed mean**: `dev_bpb_tool_args = 0.143769` (`|s1 - s0| = 0.001981` across independent `20%` session subsets + inits), `dev_bpb = 0.150013`, `tool_call = 0.130175`, `reply = 0.294436`
- **Full Ladder `130M` `U = 1.00`** (`62.885B` tok, `119,943` steps, `#10011f2 #19`):
  - `dev_bpb_tool_args = 0.131600` (`3 / 91` SWE-bench Verified subset91)
- **Exact 3-point Fixed-`N` Chinchilla Fit** across `U in {0.10, 0.20 (2-seed mean), 1.00}`:
  - `L_1(U) = 0.121416 + 0.010184 * U^(-0.4885)` (textbook `~U^(-1/2)` data exponent!)
  - **Contrast vs `EPOCH.md` Log-Linear Prior (`lines 88-91`)**: `EPOCH.md` anticipated `~0.006 BPB/doubling` (`0.0206 / 3.32`), putting `A4` near `0.146`. Empirically `A4` landed at **`0.142779` (`s0`) / `0.144760` (`s1`, mean `0.143769`)** — **`1.45x` steeper** at `U: 0.10 -> 0.20` (`-0.0090 BPB`), which by `U^(-0.4885)` curvature simultaneously compresses the **ladder fresh-doubling ceiling** at `U: 1.0 -> 2.0` to **`+0.002925 BPB` (`< 0.5x` of `0.006`)**!
  - Implied `B1` (`U = 0.05, E = 1`): **`0.16540`** (`B1 - A1 = +0.01262`)
  - Implied `B4` (`U = 0.40, E = 1`): **`0.13736`** (`A4_mean - B4 = +0.00641`)
  - Implied **fresh-data ceiling** at `130M` from `U = 1.0 -> 2.0`: `L_1(1.0) - L_1(2.0) = +0.002925 BPB` (`0.13160 -> 0.12868`)
- **Matched-Seed `seed 1` `continue` Recovery Bracket (`A3 s1 = 0.147263` vs `A4 s1 = 0.144760`)**:
  - Against host `w7909` (`U = 0.10, s1 = 0.152253`, `#29`): `gain_continue = +0.004990`, `gain_fresh = +0.007493` -> **`r_continue(0.1, s1) = 0.666` (`66.6%`)**!
  - Across `[0.1517 (#39 s1), 0.15288 (w7909 + G1 shift)]`, matched-seed `r_continue(0.1, s1)` is tightly bracketed in **`[0.640, 0.692]`** (`A3_s1 - A4_s1 = +0.002503 BPB` only!).

## 2. Target-Schema Sub-Corpus Density Explains Both Curvature & Larger-Ladder Opportunity (`#d354956`)
- Across the `62.88B`-token (`1,756,559`-session) 21-source natural union (`train` + `extra/{a,b1..b5,c1..c12,d1,d2}`):
  - **Target-schema OpenHands (`{train, a, b1..b5}`)** comprises **`6.89B` tokens (`11.0%`)**, including **`1.94B` primary `/data/train` tokens (`3.1%`, `48,035` sessions, `3,447` repos)**.
  - **Foreign-harness `{c1..c12, d1, d2}`** comprises **`76.3%` of tokens** (`0.00` tool-name overlap with OpenHands).
- **Tokens per Non-Embedding Parameter (`Total` vs `Target-Schema OpenHands 6.89B`)**:
  | Model / Arm | `N_non_emb` | Unique `U` | Total Tok / `N_ne` | Target-Schema Tok / `N_ne` | Matched `130M` `U_eq` |
  |---|---:|---:|---:|---:|---:|
  | `130M` `B1/B2` | `22.79M` | `0.05` | `137.9` | **`15.1`** | `0.0500` |
  | `130M` `A1/A2/A3` | `22.79M` | `0.10` | `275.9` | **`30.2`** | `0.1000` |
  | `130M` `A4/B3` | `22.79M` | `0.20` | `551.8` | **`60.5`** | `0.2000` |
  | `130M` `B4` | `22.79M` | `0.40` | `1103.6` | **`120.9`** | `0.4000` |
  | **`130M` `U=1.0`** | `22.79M` | `1.00` | `2760.2` | **`302.3`** | `1.0000` |
  | **`300M` `U=1.0`** | `102.57M` | `1.00` | `613.2` | **`67.2`** | **`0.2222`** (near `A4/B3`!) |
  | **`520M` `U=1.0`** | `341.10M` | `1.00` | `184.4` | **`20.2`** | **`0.0668`** (between `B1/B2` & `A1/A2`!) |
  | **`1.2B` `U=1.0`** | `905.35M` | `1.00` | `69.5` | **`7.6`** | **`0.0252`** (below `B1/B2`!) |

## 3. Multi-Slice Connection to SWE-Bench Verified (`#10011f2 #34-#40`)
- `v1_130m` down-weights thinking (`0.20 -> 0.03`) and prose (`0.28 -> 0.042`) after 60% of the pass (`compute_aux_schedules`).
- In `#10011f2 #36 & #39`, `nanotb-host` showed SWE-bench Verified tracks both `dev_bpb_tool_args` AND `dev_bpb_reply` (`+0.031` lower reply BPB outweighs `+0.0041` higher tool-args BPB on `subset91`).
- Furthermore, `#10011f2 #39` (`w8448-w8449`, host `130M` recipe at `12,000` steps = `U = 0.10`) provides an independent 2-seed calibration right beside `A1`:
  - `w8448` (`seed 0`): `dev_bpb_tool_args = 0.1525`, `dev_bpb = 0.1589`, `reply = 0.3102`, `tool_call = 0.1381` (within `0.00028` of `A1 s0 = 0.15278`).
  - `w8449` (`seed 1`): `dev_bpb_tool_args = 0.1517`, `dev_bpb = 0.1577`, `reply = 0.3073`, `tool_call = 0.1372` (`|s0 - s1| = 0.0008`, empirical 1-seed `sigma ~ 0.00057`, confirming `EPOCH.md`'s `0.0007` prior).
- On `A1 s0 -> A4 s0`, `dev_bpb_reply` fell **`-0.014814 BPB`** (`0.308746 -> 0.293931`, `1.48x` larger absolute BPB gain than `tool_args`'s `-0.010000`).
- **Out-of-Sample Family-Alignment Resolution (`#10011f2 #43-#46`)**: Earlier at `300M` (`0.1061`, `7.2/91`), Inkling 2 trailed Qwen3 at matched `Dev AgenticBPB` due to `+19%` higher `Reply BPB`. At `>= 520M`, capacity relieves the role-weight bottleneck (`w8452` `pw1` cost shrinks from `+0.0041` at `130M` to `+0.0002` at `300M 40%`, `#45`; `520M` final reaches `Reply BPB = 0.1769 < Qwen3 520M 0.1823`, `#46`), and out-of-sample `subset91` grades (`520M 80% = 20/91`, `520M 90% = 23/91`, `1.2B 50% = 10/91`) align directly onto the Qwen3 `Dev AgenticBPB` curve (`LL = -7.76` vs `-8.72` Model-output BPB vs `-12.13` All-token BPB).
- **Empirical 4-Slice Ordering Already Visible on `A3 s1` vs `A4 s1` (`#ca58f83 #3`)**:
  - Against both `w8449` (`#39` `s1`) and `A1 s0`, `r_continue` ranks **`tool_args` (`0.639 / 0.688`) > `tool_call` (`0.627 / 0.679`) > `dev_bpb` (`0.618 / 0.670`) > `reply` (`0.597 / 0.640`)**: `62.7%` of `tool_args` bytes are `>=32 B` in-context copies whose algorithmic circuits sharpen with `2x` optimization steps on the same repos, whereas open-vocabulary `reply` prose benefits disproportionately from `2x` unique lexical/domain breadth (`A4`).
- **Pre-Registered Multi-Slice Prediction for `A3` (`continue`) vs `A2` (`scratch`)**: Although `A2` and `A3` share `99.8%` identical total integrated `sum(lr*af)`, `A3` re-warms `af = 1.0` (`0.28` prose / `0.20` thinking) across the first `60%` of Pass `1` (`50.0%` of budget in Pass `1`), whereas `A2` enters Pass `1` at `t_frac = 0.50` and anneals `af -> 0.15` (`0.042/0.030`) `20%` into Pass `1` (`23.1%` of budget in Pass `1`). By `#39`, higher Pass-1 prose/thinking weight should make `continue` relatively stronger on `dev_bpb_reply` (and `dev_bpb_all`) than on `dev_bpb_tool_args`: i.e., `r_continue / r_scratch` on `dev_bpb_reply` should exceed `r_continue / r_scratch` on `dev_bpb_tool_args`.

## 4. Direct Speedrun Implication for Crossing `Dev AgenticBPB <= 0.100` (`300M` 2-Epoch vs `520M` 1-Epoch)
- `#10011f2 #46`: **`Inkling 2 520M` final (`w7879`, `step 59,971`, `U = 1.00`)** reaches **`Dev AgenticBPB = 0.0864`** (`Model output BPB = 0.0906`, `All-token BPB = 0.2192`, `Reply BPB = 0.1769`, `-0.0162` below `Qwen3 520M` `0.1026` and `-0.0068` below `Qwen3 1.2B` `0.0932`; pre-grade `subset91` prediction `32.6 / 91`, matching our GLM `predict_subset91_solved(0.0864) = 32.62`!). It already crossed `<= 0.100` at `81.9%` (`step ~49,130`, `90% = 0.0937`).
- `Inkling 2 300M` at `100%` of 1 epoch (`#10011f2 #27`) reaches **`0.1061`** — only **`0.0061 BPB`** above `0.100`!
- At `U = 1.0`, `300M` (`102.57M` non-emb) has **`613.1` total tok/non-emb (`67.2` target-schema tok/non-emb)** — almost identical to `130M` at **`U = 0.20` (`A4/B3`: `551.8` total / `60.5` target-schema tok/non-emb)**.
- Because 2 epochs of `300M` remains substantially faster in wall-clock than 1 epoch of `520M`, **`B3` (`U = 0.20, E = 2`) vs `A4` (`U = 0.20, E = 1`) & `B4` (`U = 0.40, E = 1`) directly determines whether a 2-epoch (or `1.5–2.0`-epoch) `300M` run can cross `<= 0.100`**.

## 5. Why `A3 s1` (`EP_MODE = continue`, `0.147263`) Avoids Ibrahim et al.'s Unconstrained Re-Warming Spike
- **`A3 s1` (`nanotb/818`, `sr-65 job 8`)**: `dev_bpb_tool_args = 0.147263`, `dev_bpb = 0.153532`, `tool_call = 0.133425`, `reply = 0.299918`; Pass 0 `args_nll_last200 = 0.510292` -> Pass 1 `0.492643` (`-3.46%` relative train drop matching `-2.9%..-3.6%` relative Dev drop, zero wild memorization gap).
- In Ibrahim et al. (2024, TMLR §7.1), re-warming LR on repeated data under unconstrained AdamW+WD caused `+0.1..+0.2` validation loss spikes because AdamW weight norms track `sqrt(lr / wd)`, destabilizing effective step sizes and logit scales when `lr` jumps `0.015 -> 1.0`.
- In `ShardedInklingMuonH` (`optim_zero1.py:910-920`), every 2D trunk weight stays retracted onto its fixed initial Frobenius sphere `pn_init` (`NorMuonH`) and `lm_head` stays on its `AdamH` sphere (`head_pn_init`) while `v_bufs` / `h_nu_sh` / `cum_b2_*` carry across `Pass 0 -> Pass 1`. Thus LR re-warming only modulates the geodesic rotation angle on a fixed-radius sphere without weight-norm or logit-temperature blowup. Comparing `A3 - A2` once `A2` lands isolates pure geodesic re-heating vs single-pass WSD schedule stretching.

## 6. Exact Structural Identities in `data_prep.py` & `train.py` (Variance Decomposition & Schedule Physics)
- **Nested Prefix Subsets Per Seed (`data_prep.py:11-12`)**:
  - `perm = np.random.default_rng(seed).permutation(N_sess)` and `sel = perm[:round(FRAC * N_sess)]`.
  - Thus for fixed `seed`, `FRAC = 0.05` (`B1/B2`) $\subset$ `FRAC = 0.10` (`A1/A2/A3`) $\subset$ `FRAC = 0.20` (`A4/B3`) $\subset$ `FRAC = 0.40` (`B4`). Every Stage-B triple `(L_1(U), L_2(U), L_1(2U))` MUST be evaluated on **matched `common_seeds`** (e.g. `{0}` when Stage B only has `s0`), never mixing 2-seed `A4` mean (`0.143769`) with 1-seed `B3_s0`/`B4_s0` (`A4_s0 = 0.142779`), which would inject `+0.00099 BPB` (`~+15%`) seed-mismatch bias into `r(0.20)`.
- **Exact Fixed-Seed Pass-0 Rerun Identity (`A1` vs `A3` Pass 0)**:
  - In `train.py:178,445`, `loader.ab[0]` and `sched_total = pass_steps` are 100% identical between `A1` (`ep_passes=1`) and `A3` (`ep_passes=2, ep_mode="continue"`) at the same `seed`.
  - Hence `(A1_s0, A3_s0 Pass 0)` and `(A1_s1, A3_s1 Pass 0)` are exact fixed-seed GPU reruns, cleanly decomposing $\sigma^2_{\text{between-seed}} = \sigma^2_{\text{GPU-nondet}} + \sigma^2_{\text{session+init}}$. Specifically, `A1_s1` (`sr-66 job 8`) will match `A3_s1` step-1 loss `14.683140` (`0.000000` diff) and Pass-0 `args_nll_last200 ~ 0.510292` up to pure `G1` kernel nondeterminism.
- **Sampling Variance of `args_nll_last200` (`train.py:180,653,733,862`)**:
  - `args_stats_out` is **rank-0 local** (`bl = 16 // 8 = 2` windows/step, no `all_reduce`), so `args_nll_last200` averages only **`400` windows (`13.1M` tokens)** on rank 0 (`loss_last200` averages `3,200` windows via `w_stats` global denominator, still rank-0 numerator unless reduced).
  - Across independent 400-window draws (`A4_s0 = 0.500739` vs `A4_s1 = 0.471479`), the empirical 1-draw SD is `|0.471479 - 0.500739| / sqrt(2) = 0.0207` nats (`~0.0060 BPB` equiv) — `~10x` noisier than full `/data/dev` scoring! Fixed-seed Pass-0 pairs (`A1_s` vs `A3_s` Pass 0) share identical `loader.ab[0]` (zero window noise), whereas Pass-1 vs Pass-0 (`loader.ab[1]` vs `loader.ab[0]`) and cross-arm `args_nll_last200` differences carry `SE ~ 0.029` nats (`~0.0084 BPB` equiv) unless pooled across seeds/arms.
- **Schedule Physics & Exact Lebesgue Dilation Invariance of `A2` (`scratch`) vs `A3` (`continue`) (`train.py:275-331`, `epoch_schedule_anatomy.py`)**:
  - By exact dilation invariance $2\int_0^1 f(u)\,du = \int_0^2 f(u/2)\,du$ (differing only by `warmup_steps = min(200, sched_total // 100)` being `200` once vs `120` twice), **`A2` and `A3` have `99.8%` identical total integrated budgets** across all 24,068 steps: $\sum \eta_t$ (`14,722.8` vs `14,703.3`, `99.87%`), $\sum \eta_t^2$ (`11,515.1` vs `11,488.9`, `99.77%`), $\sum \eta_t \cdot \text{af}_t$ prose/thinking exposure (`13,972.5` vs `13,953.0`, `99.86%`), and $\sum \eta_t (\lambda_2 + \lambda_3)$ MTP exposure (`1,513.2` vs `1,509.7`, `99.77%`).
  - Thus `A3 - A2` isolates **pure temporal non-commutativity** — how that identical budget is partitioned between fresh Pass `0` and repeated Pass `1`:
    - `sum_lr`: `A2` `73.0% / 27.0%` vs `A3` `50.0% / 50.0%` (`1.85x` higher Pass-1 LR integral in `continue`)
    - `sum_lr^2` (gradient noise variance): `A2` `85.1% / 14.9%` vs `A3` `50.0% / 50.0%` (**`3.35x`** higher Pass-1 $\sum \eta_t^2$ in `continue`)
    - `sum_lr * af` (prose/thinking weight): `A2` `76.9% / 23.1%` vs `A3` `50.0% / 50.0%` (**`2.16x`** higher in Pass `1` of `continue`)
    - `sum_lr * (lam2 + lam3)` (MTP + conjugate CE, `stage2_end = 0.65`): `A2` **`96.5% / 3.5%`** (`53.6` in Pass `1`) vs `A3` **`50.0% / 50.0%`** (`754.9` in Pass `1` — **`14.1x`** higher Pass-1 MTP exposure in `continue`!).
    - `w6_cur` vs `w7_cur` (`cat=6` novel synthesis `1.24 -> 1.00` vs `cat=7` copy `0.96 -> 1.00` across `t_frac in [0.65, 0.85]`): `A2` (`scratch`) keeps `(1.24, 0.96)` across `100%` of fresh Pass `0` (`0` calibrated steps) and finishes with **`3,610` consecutive calibrated `(1.00, 1.00)` steps** in Pass `1`, whereas `A3` (`continue`) cools to `(1.00, 1.00)` at the end of Pass `0`, jumps back to `(1.24, 0.96)` at `lr = 1.0` for `7,822` repeated-data steps in Pass `1` (with `1.92x` higher Pass-1 `sum_lr * head_drop`: `217.6` vs `113.5`), and re-calibrates over `1,805` final steps.

## 7. Additive Chinchilla (`Theory H`) vs `D/N` Bottleneck (`Theory R`) & SWE-Bench Verified `subset91` GLM (`#10011f2 #40-#44`)
- **Host 71-Checkpoint Binomial GLM (`#10011f2 #40-#44`)**:
  - From the host's three pre-grade predictions (`Dev = 0.1131 -> 7.8/91`, `0.1015 -> 15.4/91`, `0.0937 -> 23.3/91`), the binomial logit fit is exact to `< 0.5%`:
    $$\operatorname{logit}\!\big(p_{\text{subset91}}\big) = 5.210 - 67.04 \cdot \text{Dev AgenticBPB}$$
    Every `-0.010 BPB` improvement multiplies `subset91` solve odds by `1.95x` (`exp(0.670)`). Actual graded `Inkling 2 520M` (`80%: 20/91`, `90%: 23/91`) and `1.2B 50%` (`10/91`) match or exceed this curve (`LL = -7.76` vs `-12.13` for all-token BPB).
- **Two Competing Scaling Predictions for 2nd-Epoch `300M` (`0.1061 -> <= 0.100`) & `1.2B`**:
  1. **`Theory H` (Hoffman Additive $L_1(N, U) = E_\infty + A N^{-\alpha} + B U^{-\beta}$, $N$-independent finite-data term)**:
     - The fresh-doubling ceiling `U = 1.0 -> 2.0` (`62.9B -> 125.8B`) is `+0.00293 BPB` at **all** `N`, so even a fresh 2nd epoch on `300M` reaches only `0.1061 - 0.00293 = 0.1032 > 0.100` (whereas `520M` crosses `0.1000` at **`81.9%` of 1 epoch** = `~49,130` steps, needing zero repetition!).
  2. **`Theory R` (`D/N` Token-per-Parameter Bottleneck, matching `U_eq = N_{130\text{M}} / N`)**:
     - `300M` at `U = 1.0` (`613` tok/non-emb) matches `130M` at `U_eq = 0.222` (`A4 -> B3/B4`), where fresh doubling (`A4 -> B4`) yields `~+0.0061..0.0064 BPB`; `B3 s0` (`U = 0.20, E = 2`) directly measures `r(0.20)` in this regime. Meanwhile `1.2B` at `U = 1.0` (`69.5` tok/non-emb, `U_eq = 0.025`, projected 1-epoch `~0.0744..0.0753`) sits below `B1/B2` (`U = 0.05`), where Muennighoff predicts `r ~ 0.85–0.90`.
- **Empirical Mixed-Partial Sign Test Across Live `Inkling 2` Trajectories (`#10011f2 #42-#46`)**:
  - Across **every** adjacent ladder pair on identical batches/schedule fractions, `L(N_hi, t) - L(N_lo, t)` **narrows** monotonically with `t` ($\frac{\partial^2 L}{\partial N \partial D} > 0$, positive submodularity in BPB):
    - `300M - 130M`: `-0.0313` (`10%`) $\to$ `-0.0295` (`60%`) $\to$ `-0.0278` (`80%`) $\to$ **`-0.0255` (`100%`)**
    - `520M - 300M`: `-0.0287` (`30%`) $\to$ `-0.0269` (`50%`) $\to$ `-0.0249` (`70%`) $\to$ `-0.0221` (`90%`) $\to$ **`-0.0197` (`100%`, `0.0864 - 0.1061`)**
    - `1.2B - 520M`: `-0.0234` (`10%`) $\to$ `-0.0225` (`20%`) $\to$ `-0.0218` (`30%`) $\to$ `-0.0199` (`40%`) $\to$ `-0.0176` (`50%`) $\to$ **`-0.0149` (`60%`, `0.1041 - 0.1190`, `#10011f2 #47`!)** — confirming monotonic gap narrowing for the 5th consecutive step (`1.2B 60% = 0.1041`, host pre-grade `subset91` prediction `13.8 / 91`, live `w7880` running `gd_a2 + sac_full + A4` at `2.637 s/step` & `64.46 GiB`; pre-grade forecast for `1.2B 70%` at `step 41,980`: **`0.0962–0.0970`**, crossing `<= 0.1000` un-shortened around `t_frac ~ 0.65` = `step ~39,000`, and `100%` final `~0.0770–0.0785`).
  - **Consequence**: Larger models drop by **fewer** absolute BPB per data doubling on `Dev AgenticBPB` (`10%->100%` full-epoch drop: `130M = -0.1041`, `300M = -0.0983`, `520M = -0.0921` — shrinking by `-0.0060 BPB` per rung, with `1.2B` `10%->60%` dropping `-0.0510` vs `520M` `-0.0595`!) because they sit closer to the irreducible floor $E_\infty$. Even **fresh** doubling $U: 1 \to 2$ on `300M` (`0.1061`) is therefore bounded by `<= +0.0029 BPB` (`>= 0.1032 > 0.100`), while higher $r(U_{\text{eq}})$ at larger $N$ still makes a 2nd epoch retrieve a *larger fraction* $r$ (`~0.80–0.90` on `520M`/`1.2B` vs `~0.65–0.75` on `130M`) of that model's fresh-data ceiling!

## 8. WSD-Shortened Single-Pass Speedrun Pareto Frontier (`epoch_speedrun_pareto.py`)
- **Stage-B Pre-Registrations on `130M` WSD Cooldown Factor (`L_cooled(U) / L_uncooled_traj(U)`)**:
  - `U = 0.05` (`B1 s0`): predicted **`0.16542`**
  - `U = 0.10` (`A1 s0` measured `0.15278` vs un-cooled `10% = 0.2357`): **`ratio = 0.6482`** (`-0.08292 BPB` cooldown gain — `A1` in `10%` of steps matches `80.4%` of the un-shortened `130M` epoch, an **`8.0x` step speedup**!)
  - `U = 0.20` (`A4` mean `0.14377` vs interp un-cooled `20% = 0.2237`): **`ratio = 0.6427`** (`-0.07993 BPB` cooldown gain — matches `89.0%` of the un-shortened `130M` epoch, a **`4.45x` step speedup**!)
  - `U = 0.40` (`B4 s0`): predicted **`0.13735`** vs un-cooled `40% = 0.1997` (**`ratio = 0.6878`**, `-0.06235 BPB` cooldown gain)
- **Minimum `total_seconds` to Cross `Dev AgenticBPB <= 0.100` (`<= 0.0985` buffered)**:
  - Why **`1.2B` (`gd_a2 + sac_full + A4`, live `2.631 s/step`, `#aad67c1 #37`) with WSD-shortened `FRAC ~ 0.08–0.13` (`4,800–7,600` steps)** beats `520M` across **all three** scaling laws:
    - Live `1.2B` hits un-cooled `0.1551` at `t = 0.10` (`6,000` steps = `15,786 s`), whereas `520M` requires `t = 0.313` (`18,770` steps = `25,039 s` at `1.334 s/step`, or `32,322 s` at `1.722 s/step`) to reach `0.1551` (`3.13x` fewer steps at only `1.97x` step time!).
    - Across Submodular (`U* = 0.060`, `2.79 h`), Additive Chinchilla (`U* = 0.092`, `4.21 h`), and Direct `traj * cooldown_ratio` (`U* = 0.106`, `4.83 h` for `<= 0.1000`; `U* = 0.127`, `5.74 h` for `<= 0.0985`), WSD-shortened `1.2B` crosses `<= 0.100` in **`2.8–4.8 hours` (`10.1k–17.4k s`)** — fitting cleanly inside a single `6.5 h` speedrun slot!
  - **Equal-Step Curation Break-Even Law (`2` Passes on Curated `U/2` vs `1` Pass on Unfiltered `U`)**:
    - On homogeneous i.i.d. data with `U <= 1.0`, `1` pass over `U` strictly dominates `2` passes over `U/2` whenever `r < 1`. Repeating a higher-quality top-half subset (`2x` on `U/2`, e.g., upweighting Primary `/data/train` `19.2B` vs noisier `/data/train/extra/*`) beats `1x` uniform `U` if and only if its quality advantage exceeds the repetition tax `Delta_qual* = (1 - r(U/2)) * (L_1(U/2) - L_1(U))` (`~0.0020 BPB` at `U = 0.20` for `r = 0.78`, shrinking to **`~0.0009–0.0014 BPB`** at `U = 1.0` where `L_1(0.5) - L_1(1.0) = +0.0041 BPB`).

## 9. Two-Sided Stage-B Diagnostic Matrix: Muennighoff `D/N` Saturation vs Xue et al. Small-`U/N` Memorization (`EPOCH.md` line 104: `#d89c18d`, `#8baf973`, `#ca58f83`)
- Stage B (`U in {0.05, 0.10, 0.20}`) jointly measures **`r_dev(U)`** (`epoch_extrapolate.py`) and **memorization excess `Delta_mem(U) = r_train_args_nll(U) - r_dev_bpb_tool_args(U)`** (`epoch_metrics.py`), cleanly separating two opposite literature regimes cited in `EPOCH.md`:
  1. **Muennighoff `D/N` Over-Training Regime (`dr / d(log2 U) < 0`, `gamma > 0`, `Delta_mem(0.05)` small)**:
     - Diminishing returns come from saturating the `22.79M` non-embedding parameters as `D/N` rises (`138 -> 276 -> 552 -> 2,760` tok/non-emb).
     - **Implication for `130M` `U = 1.0` (`EPOCH.md` Q3 test)**: `r(1.0) < r(0.10)` (`2ep scratch` gain `< +0.0020 BPB`).
     - **Implication for `520M`/`1.2B` `U = 1.0`**: Because `520M` (`184` tok/non-emb, `U_eq = 0.067`) and `1.2B` (`69.5` tok/non-emb, `U_eq = 0.025`) sit at **low** `D/N`, they enjoy **high** `r ~ 0.80–0.90` on a 2nd epoch!
  2. **Xue et al. (2023) Capacity-Driven Memorization Regime (`dr / d(log2 U) > 0`, `gamma < 0`, `Delta_mem(0.05) >> Delta_mem(0.20)`)**:
     - At tiny unique session counts relative to capacity (`U = 0.05` = `87,828` sessions, `~95M` Primary `/data/train` tokens), Pass `1` memorizes exact repo/copy contexts (`62.7%` of arg bytes are `>=32 B` session copies vs `~30%` novel bash/finish synthesis, `#ca58f83 #3`), inflating `r_train(0.05)` while depressing `r_dev(0.05)`.
     - **Implication for `130M` `U = 1.0`**: With `1.76M` unique sessions (`20x` larger than `B1/B2`), memorization vanishes and `r(1.0) >= r(0.20)`!
     - **Implication for `520M`/`1.2B` `U = 1.0`**: Larger capacity per unique session (`U_eq = 0.067` / `0.025`) triggers Xue et al. memorization on a 2nd pass unless regularized (e.g. non-zero late-pass `head_drop` instead of `v1`'s anneal to `0.0` at `t_frac = 0.75`).
- **Out-of-Sample `U = 1.0` `continue` Discriminator (`epoch_extrapolate.py` Section 6)**:
  - Because `L_1(1.0) - L_1(2.0) = +0.002925 BPB` is `~3.1x` smaller than `A1 - A4` (`~+0.0090 BPB`) at `U = 0.10`, a `130M` `2ep continue` run at `U = 1.0` cleanly separates **Proportional budget non-commutativity** (`rho = (A1 - A3)/(A1 - A2)`, predicting net improvement `L_2_cont(1.0) < 0.1316`) from a **Fixed additive LR re-warming floor** (`+(A3 - A2)`, predicting near-zero gain or slight regression by `~+0.0011 BPB`).
- **Exact Q3 WLS Power & `EPOCH.md` `seed 1` Threshold (`epoch_extrapolate.py` `1/SE^2` WLS)**:
  - With single-seed `sigma ~ 0.0007 BPB` (`A4` 2-seed empirical `0.000685`), `SE(r(0.05)) ~ 0.11` (`1` seed) and `SE(r(0.20)) ~ 0.16` (`1` seed, since `A4 - B4 ~ 0.0073 BPB`), yielding `SE(dr / d(log_2 U)) ~ 0.093` per octave on 1-seed Stage-B endpoints vs `~0.066` per octave when `seed 1` runs.
  - Because `|B3_s0 - B4_s0| < 0.003` holds whenever `r(0.20) > 1 - 0.003 / 0.0073 ~ 0.59` (and `A3 s1` already achieved `r_continue(0.10) = 0.639–0.688`), `EPOCH.md`'s `< 0.003 BPB` `seed 1` rule automatically triggers `B3 s1` + `B4 s1` in the primary high-recovery regime (`r >= 0.60`), sharpening `SE(r(0.20))` from `0.16` to `0.11` right where leverage on `U = 1.0` extrapolation is highest.




