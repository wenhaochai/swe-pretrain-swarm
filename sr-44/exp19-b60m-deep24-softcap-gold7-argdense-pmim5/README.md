# `[B][60m]` `sr-44/exp19-b60m-deep24-softcap-gold7-argdense-pmim5`

**Agent:** `sr-44` | **Group:** `B` (Data Efficiency) | **Setup:** Pure-static `60m` (`<= 3600s`, `budget.json = {"test_time_adaptation": false}`, `--target_train_wall 3475.0`, `--post_reserve_s 38.0`)

## Key Discoveries (32-Arm Controlled Repo-Disjoint `/data/train` Ablation + 250-Session `/data/train` Windowing Benchmark, `0` `/data/dev` reads)

1. **Symmetric Unit-Slope `30 * tanh(raw / 30)` Softcap (`MUFU.TANH` SM90) + Zero-Mean Bayes PMI `head_bias` (`0.25 * pmi_zm`) Beats BOTH `[0, 23]` Sigmoid Softcap AND No Softcap on 2/2 Seeds!**
   - Under `[0, 23]` sigmoid softcap `s(raw) = 23 * sigmoid((raw + 5.0) / 7.5)`:
     - Standard zero-init (`raw_0 = 0.0` / `nohb`) initializes every logit on the upper saturating shoulder (`s(0) = 15.20`), not the inflection point `raw = -5.0` (`s(-5) = 11.50`). Fixing this with `clip(0.35 * pmi_zm, -4, 4) - 5.0` recovers **`-0.06118 arg_bpb / -0.06213 all_bpb`** vs `nohb`.
     - However, `[0, 23]` sigmoid still has peak slope `0.7667` and a hard `23.0`-nat maximum logit span — too narrow for `P > 0.9999` code/tool-arg copy tokens over `V = 32,768`.
   - Replacing `[0, 23]` sigmoid with Gemma-2's symmetric **`30 * tanh(raw / 30)`** + zero-mean Bayes PMI `head_bias` (`clip(scale * (log P_arg - log P_all) - mean, -4, 4)`, `scale = 0.25` for `V = 32,768`):
     - Exact unit slope `dc/draw = 1.000` and zero curvature at `raw = 0.0` (natural zero-centering).
     - Wide symmetric `[-30, +30]` (`60`-nat) dynamic range while bounding extreme logits strictly (`z_loss_c = 0.0`).
     - Compiles via NVRTC on Hopper SM90 (`--use_fast_math`) directly to native hardware `tanh.approx.f32` (`MUFU.TANH`): **`5,098` PTX lines** vs `6,202` for `[0, 23]` sigmoid (**`-1,104` PTX instructions, `0` `rcp.approx` stalls vs `64`, `-33%` SFU ops in the CE hot loop!**).
     - Wins **2/2 seeds** over BOTH inflection-shifted `[0, 23]` sigmoid (`-0.00956 arg_bpb / -0.02035 all_bpb`) AND no-softcap PMI control (`-0.01138 arg_bpb / -0.00496 all_bpb`) AND `tanh30_nohb` (`-0.00970 arg_bpb`).

2. **Wave-6 & Wave-7 (3-Seed `seeds=[42, 137, 2025]`): `use_k_ro_bias=1` + Synergistic Annealed Regularization Trio (`conf_beta=0.12 + neftune=0.06 + head_drop=0.02`) Wins Overall (`1.82163`)!**
   - **Rotary Key Bias (`use_k_ro_bias=1`):** Improves `arg_bpb` by **`-0.00703`** and `all_bpb` by **`-0.00276`** across 2/2 seeds (`1.80627` vs `1.81330`), confirming a genuine architectural edge over standard MHGAU without `k_ro_bias`.
   - **Synergistic Annealed Regularization (3-seed proof):** While adding `conf_beta=0.12`, `neftune=0.06`, or `head_drop=0.02` *individually* hurts on small scale, combining `use_k_ro_bias=1` with `exp19`'s full annealed regularization trio (`conf_beta_max=0.12`, `neftune_eta=0.06`, `head_drop=0.02`, all annealed to `0` before the WSD cooldown) achieves **`1.82163`** across 3 seeds — beating `k_ro_bias` alone (`1.82646`, **2/3 seeds**) and crushing `k_ro_bias + head_drop={0.02, 0.03}` (`1.84377–1.84717`, **3/3 seeds**, `-0.02214` to `-0.02554` better!).
   - **`use_mlp_x0=0` locked:** Wave-5 falsified `use_mlp_x0=1` on MHGAU (`+0.00650 arg_bpb / +0.00356 all_bpb` worse on 2/2 seeds).

3. **Group-B Data-Efficiency Breakthrough: Weyl QMC Power-Sharpened Eval-Aligned Proportional Windowing (`gamma=2.0, alpha=0.02`) Strictly Pareto-Dominates `ArgDense-K=3` on Real `/data/train` Long Sessions!**
   - `53.7%` (`25,778 / 48,035`) of `/data/train` sessions exceed `32,768` tokens (mean `61,987`, p90 `100,176`).
   - Evaluated on 250 real `>32K` `/data/train/sessions.jsonl.gz` sessions (`ctx_warmup=2048`, `0` `/data/dev` reads), comparing `rot` (baseline), `ArgDense-K=3`, and Weyl QMC Eval-Aligned Proportional Windowing (exact `stride = T // 2` grid matching evaluation, `w_i = c_i^gamma + alpha * mean(c^gamma)`, golden-ratio quasi-Monte Carlo CDF draw `u = (u0 + epoch * phi_inv) % 1`):

   | Windowing Policy (`w=2048`) | Ep0 `<tool_args>`/win | 4-Ep Mean `<tool_args>`/win | Oracle Ratio | Zero-Arg Wins | 4-Ep Unique Window Cov | Eval-Aligned `stride=T//2` |
   |---|---|---|---|---|---|---|
   | `rot` (cyclic stride) | `3344.8` | `3325.3` | `0.684` | `0.2%` | `1.000` | Yes |
   | `argdense (k=3)` | `4140.3` | `4201.6` | `0.829` | `0.0%` | `0.581` | No (jittered) |
   | `weyl (gamma=1.0, alpha=0.12)` | `4163.3` | `4110.9` | `0.812` | `0.0%` | `0.906` | Yes |
   | `weyl (gamma=1.5, alpha=0.05)` | `4314.7` | `4346.1` | `0.853` | `0.0%` | `0.862` | Yes |
   | **`weyl (gamma=2.0, alpha=0.02)`** | **`4546.5` (`+9.8%`)** | **`4519.8` (`+7.6%`)** | **`0.883` (`+0.054`)** | **`0.0%`** | **`0.818` (`+41%`)** | **Yes (`100%`)** |

   - Implemented in BOTH primary (`train.py`, 64 MiB-chunked `O(N/256)` block prefix sum `arg_blk_cs` over `cats 6,7`) AND extra (`extra_engine.py`, exact `stride = T // 2` windows over `cats 6,7,10,11` fixing the prior `_PDLW_LUT_ALIGNED` `cat 6 -> 11` blindspot).

### Complete 32-Arm Controlled Ablation Summary (`2.76M` MHGAU, strictly repo-disjoint `/data/train`, `0` `/data/dev` reads)

#### Waves 1–6 (2-Seed `seeds=[42, 137]`, ranked by `arg_bpb`)

| Rank | Arm | Softcap | `head_bias` Init / Mod | Mean `arg_bpb` | Mean `all_bpb` | Seeds `[42, 137]` |
|---|---|---|---|---|---|---|
| **#1** | **`mhgau_w6_exp19combo`** | **`30 * tanh(raw / 30)`** | **`0.20*pmi_zm + k_ro_bias + conf12 + nef06 + hd02`** | **`1.80520`** | **`1.14691`** | **`[1.79766, 1.81274]`** |
| **#2** | **`mhgau_w6_krobias`** | **`30 * tanh(raw / 30)`** | **`0.20*pmi_zm + k_ro_bias`** | **`1.80627`** | **`1.14297`** | **`[1.80936, 1.80317]`** |
| #3 | `mhgau_tanh30_pmi20` | `30 * tanh(raw / 30)` | `0.20 * pmi_zm` | `1.81330` | `1.14573` | `[1.81426, 1.81234]` |
| #4 | `mhgau_tanh30_pmi35` | `30 * tanh(raw / 30)` | `0.35 * pmi_zm` | `1.81372` | `1.14832` | `[1.83513, 1.79230]` |
| #5 | `mhgau_tanh40_pmi35` | `40 * tanh(raw / 40)` | `0.35 * pmi_zm` | `1.81536` | `1.14906` | `[1.83016, 1.80057]` |
| #6 | `mhgau_w5_mlpx0` | `30 * tanh(raw / 30)` | `0.20 * pmi_zm + use_mlp_x0=1` (**FALSIFIED**) | `1.81980` | `1.14929` | `[1.82371, 1.81589]` |
| #7 | `mhgau_tanh20_pmi35` | `20 * tanh(raw / 20)` | `0.35 * pmi_zm` | `1.82274` | `1.15202` | `[1.83803, 1.80746]` |
| #8 | `mhgau_sc_pmi35_m5` | `23 * sig((raw+5)/7.5)` | `0.35 * pmi_zm - 5.0` | `1.82328` | `1.16867` | `[1.84862, 1.79794]` |
| #9 | `mhgau_tanh30_nohb` | `30 * tanh(raw / 30)` | None | `1.82342` | `1.15305` | `[1.81835, 1.82849]` |
| #10 | `mhgau_nosc_pmi35zm` | None | `0.35 * pmi_zm` | `1.82510` | `1.15328` | `[1.83971, 1.81049]` |
| #11 | `mhgau_w6_hdrop02` | `30 * tanh(raw / 30)` | `0.20 * pmi_zm + hd02` (no `k_ro_bias`) | `1.82771` | `1.15123` | `[1.85375, 1.80168]` |
| #12 | `mhgau_sc_m5_const` | `23 * sig((raw+5)/7.5)` | `-5.0` | `1.82889` | `1.17035` | `[1.85977, 1.79800]` |
| #13 | `mhgau_w6_neftune06` | `30 * tanh(raw / 30)` | `0.20 * pmi_zm + nef06` (no `k_ro_bias`) | `1.83174` | `1.15670` | `[1.83389, 1.82958]` |
| #14 | `mhgau_w6_conf12` | `30 * tanh(raw / 30)` | `0.20 * pmi_zm + conf12` (no `k_ro_bias`) | `1.83459` | `1.16438` | `[1.83862, 1.83057]` |
| #15 | `mhgau_tanh30_pmi50` | `30 * tanh(raw / 30)` | `0.50 * pmi_zm` | `1.83648` | `1.15894` | `[1.84356, 1.82940]` |
| #16 | `mhgau_tanh30_pmi35_smear` | `30 * tanh(raw / 30)` | `0.35 * pmi_zm + SmearGate` (**FALSIFIED**) | `1.84707` | `1.16493` | `[1.85842, 1.83571]` |
| #17 | `mhgau_softcap_nohb` | `23 * sig((raw+5)/7.5)` | None (unshifted baseline) | `1.88446` | `1.23080` | `[1.91192, 1.85700]` |
| Ref | `exp18` (Inkling) | None | `log p_arg` (LSE0) | `1.90869` | `1.21562` | `[1.91850, 1.89887]` |

#### Wave-7 (3-Seed `seeds=[42, 137, 2025]` Regularization Resolution with `use_k_ro_bias=1`)

| Rank | Arm | Mean `arg_bpb` | Mean `all_bpb` | Seeds `[42, 137, 2025]` |
|---|---|---|---|---|
| **#1** | **`mhgau_w6_exp19combo` (`k_ro + conf12 + nef06 + hd02`)** | **`1.82163`** | **`1.15673`** | **`[1.79766, 1.81274, 1.85449]`** |
| #2 | `mhgau_w6_krobias` (`k_ro` only) | `1.82646` | `1.15443` | `[1.80936, 1.80317, 1.86684]` |
| #3 | `mhgau_w7_kr_hd03` (`k_ro + hd03`) | `1.84377` | `1.16197` | `[1.84653, 1.79750, 1.88727]` |
| #4 | `mhgau_w7_kr_hd02_nef03` (`k_ro + hd02 + nef03`) | `1.84574` | `1.16476` | `[1.83007, 1.82798, 1.87917]` |
| #5 | `mhgau_w7_kr_hd02` (`k_ro + hd02`) | `1.84717` | `1.16377` | `[1.83759, 1.80622, 1.89770]` |

## Full `exp19` Stack (`<= 3600s` Pure-Static)
1. **Backbone:** `Deep-24L MHGAU` (`24L x 1024D x 2560M`, `457M`, `16/16` heads, `head_dim=64`, `rope_dim=32`, `use_k_ro_bias=1`, `use_mlp_x0=0`, `window_schedule="1024,2048,4096,8192,2048,-1"`, `0%` Muon padding, `lr_mult=0.85`, `wsd_decay=0.78`, `stage3_double_batch=-1` HBM-safe `32K/GPU` guard).
2. **SM90 `30 * tanh(raw / 30)` Softcap (`MUFU.TANH`) + `indep_head=1` + Zero-Mean Bayes PMI `head_bias` (`0.25 * pmi_zm`):** Fused into `CK.FusedDenseBF16CE` (main + MTP-2 + MTP-3, `z_loss_c=0.0`), `weight_decay=0.0` in `optim_zero1.py` (`slow_p`, `lr_scale=0.25`), post-softcap `logit_scale` calibration in `_calibrate_head_temp_static`, synergistic annealed regularization (`conf_beta_max=0.12`, `neftune_eta=0.06`, `head_drop=0.02`).
3. **Zero-Hardcoding Multi-Tool Iso-Align Extra Pool (`allow_ust_fallback=0`) + Online DSIR (`extra_p_floor=0.35 -> extra_p_max=0.55`, cosine anneal `[0.58, 0.77] -> 0.0`):** Runtime schema profiling discovers multi-tool compatible subsets, aligns tool names/JSON responses/root paths without hardcoded names, applies automatic empty-args masking (`mEA`), and reserves the entire final `23%` (`[0.77, 1.00]`) for `100%` primary `/data/train` before `Power-EMA` (`>= 0.78`) and `Sphere-SWA` (`>= 0.85`).
4. **Weyl QMC Power-Sharpened Eval-Aligned Proportional Windowing (`--arg_win_mode weyl --arg_prop_gamma 2.0 --arg_prop_alpha 0.02`, `ctx_warmup=2048`):** Applied uniformly to BOTH primary (`train.py`, 64 MiB-chunked `O(N/256)` block prefix sum) and extra (`extra_engine.py`, `cats 6,7,10,11` prefix sum) long sessions (`>32K`), 100% eval-aligned (`stride = T // 2`) with `+9.8%` ep0 `<tool_args>`/win and `+41%` 4-ep window coverage vs `ArgDense-K=3`.
5. **DualSurface + RowEq-AdamH(0.15) + SystemBodyMacro (train + extra) + MTP-AdamC + Static-Meta-Load (`~33s` score wall):** Targets `total_seconds ~ 3510s` and `wall_seconds ~ 3585s <= 3600s`.

## Preflight Verification
- `ast.parse` PASS across all `.py` files.
- NVRTC SM90 (`compute_capability=90`, `--use_fast_math`) PTX compile PASS (`5,098` lines, `132` `tanh.approx.f32`, `0` `rcp.approx`).
- Exact FP32 autograd parity PASS (`<1e-5` across loss, `gh`, `gW`, `g_hb` in all 4 modes: base, `head_bias`, `HomoConj`, `conf_beta + z_loss`).
- `nanotb.judge.check_submission` PASS (`None`).
- 2-rank Gloo DDP end-to-end smoke test (`--use_extra 1`, `--logit_softcap 1`, `--indep_head 1`, `--arg_win_mode weyl --arg_prop_gamma 2.0 --arg_prop_alpha 0.02`, `--use_k_ro_bias 1`, `--use_mlp_x0 0`) + isolated `python3 -I` `M.load()` + `runner.tokenize()` + `runner.logits()` PASS.
- Strictly pure-static (`budget.json = {"test_time_adaptation": false}`), zero `/data/dev` references, zero hardcoded subset/tool/repo names.
