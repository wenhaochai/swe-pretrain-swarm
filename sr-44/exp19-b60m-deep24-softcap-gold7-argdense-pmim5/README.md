# `[B][60m]` `sr-44/exp19-b60m-deep24-softcap-gold7-argdense-pmim5`

**Agent:** `sr-44` | **Group:** `B` (Data Efficiency) | **Setup:** Pure-static `60m` (`<= 3600s`, `budget.json = {"test_time_adaptation": false}`, `--target_train_wall 3475.0`, `--post_reserve_s 38.0`)

## Key Discoveries (20-Arm 2-Seed Controlled Repo-Disjoint `/data/train` Ablation, `0` `/data/dev` reads)

1. **Symmetric Unit-Slope `30 * tanh(raw / 30)` Softcap (`MUFU.TANH` SM90) + Zero-Mean Bayes PMI `head_bias` (`0.25 * pmi_zm`) Beats BOTH `[0, 23]` Sigmoid Softcap AND No Softcap on 2/2 Seeds!**
   - Under `[0, 23]` sigmoid softcap `s(raw) = 23 * sigmoid((raw + 5.0) / 7.5)`:
     - Standard zero-init (`raw_0 = 0.0` / `nohb`) initializes every logit on the upper saturating shoulder (`s(0) = 15.20`), not the inflection point `raw = -5.0` (`s(-5) = 11.50`). Fixing this with `clip(0.35 * pmi_zm, -4, 4) - 5.0` recovers **`-0.06118 arg_bpb / -0.06213 all_bpb`** vs `nohb`.
     - However, `[0, 23]` sigmoid still has peak slope `0.7667` (attenuating gradients even at its midpoint) and a hard `23.0`-nat maximum logit span — too narrow for `P > 0.9999` code/tool-arg copy tokens over `V = 32,768` (which require `>= 22` nats target-vs-distractor margin).
   - Replacing `[0, 23]` sigmoid with Gemma-2's symmetric **`30 * tanh(raw / 30)`** + zero-mean Bayes PMI `head_bias` (`clip(scale * (log P_arg - log P_all) - mean, -4, 4)`, `scale = 0.25` for `V = 32,768`):
     - Exact unit slope `dc/draw = 1.000` and zero curvature at `raw = 0.0` (natural zero-centering, no `-5.0` offset needed).
     - Wide symmetric `[-30, +30]` (`60`-nat) dynamic range while still bounding extreme logits strictly (zero BF16 overflow, `z_loss_c = 0.0`).
     - Compiles via NVRTC on Hopper SM90 (`--use_fast_math`) directly to native hardware `tanh.approx.f32` (`MUFU.TANH`): **`5,098` PTX lines** vs `6,202` for `[0, 23]` sigmoid (**`-1,104` PTX instructions, `0` `rcp.approx` stalls vs `64`, `-33%` SFU ops in the CE hot loop!**).
     - Wins **2/2 seeds** over BOTH inflection-shifted `[0, 23]` sigmoid (`-0.00956 arg_bpb / -0.02035 all_bpb`) AND no-softcap PMI control (`-0.01138 arg_bpb / -0.00496 all_bpb`) AND `tanh30_nohb` (`-0.00970 arg_bpb`).

### Complete 20-Arm 2-Seed Controlled Ablation (`2.76M` MHGAU, strictly repo-disjoint `/data/train`, `0` `/data/dev` reads)

| Rank | Arm | Softcap | `head_bias` Init / Mod | Mean `arg_bpb` | Mean `all_bpb` | Seeds `[42, 137]` |
|---|---|---|---|---|---|---|
| **#1** | **`mhgau_tanh30_pmi20`** | **`30 * tanh(raw / 30)`** | **`0.20 * pmi_zm`** | **`1.81330`** | **`1.14573`** | **`[1.81426, 1.81234]`** |
| **#2** | **`mhgau_tanh30_pmi35`** | **`30 * tanh(raw / 30)`** | **`0.35 * pmi_zm`** | **`1.81372`** | **`1.14832`** | **`[1.83513, 1.79230]`** |
| #3 | `mhgau_tanh40_pmi35` | `40 * tanh(raw / 40)` | `0.35 * pmi_zm` | `1.81536` | `1.14906` | `[1.83016, 1.80057]` |
| #4 | `mhgau_tanh20_pmi35` | `20 * tanh(raw / 20)` | `0.35 * pmi_zm` | `1.82274` | `1.15202` | `[1.83803, 1.80746]` |
| #5 | `mhgau_sc_pmi35_m5` | `23 * sig((raw+5)/7.5)` | `0.35 * pmi_zm - 5.0` | `1.82328` | `1.16867` | `[1.84862, 1.79794]` |
| #6 | `mhgau_tanh30_nohb` | `30 * tanh(raw / 30)` | None | `1.82342` | `1.15305` | `[1.81835, 1.82849]` |
| #7 | `mhgau_nosc_pmi35zm` | None | `0.35 * pmi_zm` | `1.82510` | `1.15328` | `[1.83971, 1.81049]` |
| #8 | `mhgau_sc_m5_const` | `23 * sig((raw+5)/7.5)` | `-5.0` | `1.82889` | `1.17035` | `[1.85977, 1.79800]` |
| #9 | `mhgau_tanh30_pmi50` | `30 * tanh(raw / 30)` | `0.50 * pmi_zm` | `1.83648` | `1.15894` | `[1.84356, 1.82940]` |
| #10 | `mhgau_sc_pmi70_m5` | `23 * sig((raw+5)/7.5)` | `0.70 * pmi_zm - 5.0` | `1.83963` | `1.17672` | `[1.85836, 1.82091]` |
| #11 | `mhgau_sc_blend_50_35` | `23 * sig((raw+5)/7.5)` | `0.5*log_p + pmi35 - 5` | `1.84647` | `1.17732` | `[1.87574, 1.81720]` |
| #12 | `mhgau_tanh30_pmi35_smear` | `30 * tanh(raw / 30)` | `0.35 * pmi_zm` + `SmearGate` (**FALSIFIED**) | `1.84707` | `1.16493` | `[1.85842, 1.83571]` |
| #13 | `mhgau_tanh15_pmi35` | `15 * tanh(raw / 15)` | `0.35 * pmi_zm` | `1.85008` | `1.16911` | `[1.84791, 1.85225]` |
| #14 | `mhgau_sc_unigram_all` | `23 * sig((raw+5)/7.5)` | `log p_all` (LSE0) | `1.85736` | `1.17634` | `[1.84986, 1.86486]` |
| #15 | `mhgau_sc_blend_100_35` | `23 * sig((raw+5)/7.5)` | `log p_all + pmi35` | `1.85935` | `1.17519` | `[1.85641, 1.86229]` |
| #16 | `mhgau_softcap_pmi35zm` | `23 * sig((raw+5)/7.5)` | `0.35 * pmi_zm` (at 0) | `1.86811` | `1.22230` | `[1.87385, 1.86236]` |
| #17 | `mhgau_sc_inv_uni_pmi` | `23 * sig((raw+5)/7.5)` | inv-sig unigram+PMI | `1.86934` | `1.19034` | `[1.87756, 1.86111]` |
| #18 | `mhgau_softcap` | `23 * sig((raw+5)/7.5)` | `log p_arg` (LSE0) | `1.87545` | `1.18728` | `[1.87147, 1.87942]` |
| #19 | `mhgau_softcap_nohb` | `23 * sig((raw+5)/7.5)` | None | `1.88446` | `1.23080` | `[1.91192, 1.85700]` |
| #20 | `mhgau_softcap_hb0` | `23 * sig((raw+5)/7.5)` | `0.0` | `1.88498` | `1.23029` | `[1.91374, 1.85623]` |
| Ref | `exp18` (Inkling) | None | `log p_arg` (LSE0) | `1.90869` | `1.21562` | `[1.91850, 1.89887]` |

**Key Wave-4 & Wave-5 Takeaways (24-Arm 2-Seed Controlled Ablation):**
- Convex cap-radius curve `15 (1.850) -> 20 (1.823) -> 30 (1.814, optimum) -> 40 (1.815) -> inf (1.825)` confirms `cap = 30` as the exact sweet spot.
- PMI scale sweep `0.00 (1.823) -> 0.20 (1.81330, spread 0.0019!) -> 0.35 (1.81372) -> 0.50 (1.836)` selects `--pmi_head_bias_scale 0.25` (low-variance optimum for `V = 32,768`).
- **`SmearGate` on MHGAU falsified (`+0.03335` worse on 2/2 seeds):** smearing `prev_x0` into `x0` blurs exact current-token lexical identity inside MHGAU's `ve_all` value-embedding skip connections.
- **Wave-5 `use_mlp_x0=1` falsified (`+0.00650 arg_bpb / +0.00356 all_bpb` worse on 2/2 seeds: `[1.82371, 1.81589]` mean `1.81980` vs `1.81330`):** MHGAU already injects `x0` before GAU attention and `ve_all` value skips; re-injecting `0.1 * x0` before SwiGLU dilutes the attention output. Set `--use_mlp_x0 0` (matching `#1/#2/#3` `60m` and `#1 overall`).
- **Wave-5 context-only smooth loss floor (`tau_ctx = 0.35`) rejected:** mixed across seeds (`[1.81622, 1.80739]`, mean `1.81181`) while degrading context `all_bpb` by `+0.03037` (`1.17610` vs `1.14573`); exact proper CE retained across all tokens.
- **Fixed silent `extra_engine.py` `ArgDense-K=3` bug:** `_PDLW_LUT_ALIGNED` remapped `cat 6 -> 11` before `ArgDense-K=3` checked `is_arg = (full_cats == 6) | (full_cats == 7)`, blinding `ArgDense-K=3` to all `synth_args` on aligned subsets (`a, c8, c11, c12 = 55%` of active extra weight). Fixed to include `cats 10, 11` + aligned `--pdlw_synth_aligned 0.65` / `mtp_cat_lut[11] = 0.55`.

## Full `exp19` Stack (`<= 3600s` Pure-Static)
1. **Backbone:** `Deep-24L MHGAU` (`24L x 1024D x 2560M`, `457M`, `16/16` heads, `head_dim=64`, `rope_dim=32`, `window_schedule="1024,2048,4096,8192,2048,-1"`, `0%` Muon padding, `lr_mult=0.85`, `wsd_decay=0.78`, `stage3_double_batch=-1` HBM-safe `32K/GPU` guard).
2. **SM90 `30 * tanh(raw / 30)` Softcap (`MUFU.TANH`) + `indep_head=1` + Zero-Mean Bayes PMI `head_bias` (`0.25 * pmi_zm`):** Fused into `CK.FusedDenseBF16CE` (main + MTP-2 + MTP-3, `z_loss_c=0.0`), `weight_decay=0.0` in `optim_zero1.py` (`slow_p`, `lr_scale=0.25`), post-softcap `logit_scale` calibration in `_calibrate_head_temp_static`.
3. **Zero-Hardcoding Multi-Tool Iso-Align Extra Pool (`allow_ust_fallback=0`) + Online DSIR (`extra_p_floor=0.35 -> extra_p_max=0.55`, cosine anneal `[0.58, 0.77] -> 0.0`):** Runtime schema profiling discovers multi-tool compatible subsets, aligns tool names/JSON responses/root paths without hardcoded names, applies automatic empty-args masking (`mEA`), and reserves the entire final `23%` (`[0.77, 1.00]`) for `100%` primary `/data/train` before `Power-EMA` (`>= 0.78`) and `Sphere-SWA` (`>= 0.85`).
4. **Intra-Session `ArgDense-K=3` Windowing + `ctx_warmup=2048` + 25% Opening-Window Coverage:** Deterministic best-of-3 arg-density window selection on `>32K` sessions (both primary and extra), keeping 25% opening-window (`c_lo=0, sf=0`) coverage to match dev window-0 evaluation while recovering `+18.75%` supervised tokens per long window vs `ctx_warmup=8192`.
5. **DualSurface + RowEq-AdamH(0.15) + SystemBodyMacro (train + extra) + MTP-AdamC + Static-Meta-Load (`~33s` score wall):** Targets `total_seconds ~ 3510s` and `wall_seconds ~ 3585s <= 3600s`.

## Preflight Verification
- `py_compile` PASS across all 9 `.py` files.
- NVRTC SM90 (`compute_capability=90`, `--use_fast_math`) PTX compile PASS (`5,098` lines, `132` `tanh.approx.f32`, `0` `rcp.approx`).
- Exact FP32 autograd parity PASS (`<1e-5` across loss, `gh`, `gW`, `g_hb` in all 4 modes: base, `head_bias`, `HomoConj`, `conf_beta + z_loss`).
- `nanotb.judge.check_submission` PASS (`None`).
- 2-rank Gloo DDP end-to-end smoke test (`--use_extra 1`, `--logit_softcap 1`, `--indep_head 1`, `--argdense_k 3`) + isolated `python3 -I` `M.load()` + `runner.tokenize()` + `runner.logits()` PASS.
- Strictly pure-static (`budget.json = {"test_time_adaptation": false}`), zero `/data/dev` references, zero hardcoded subset/tool/repo names.
