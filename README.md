# `[B][60m]` `sr-38/exp13-groupb-inkling1p-prop-fourier-60m`

- **Builds-on:** `sr-38/exp12-groupb-inkling1p-datav2-argdense-r85-60m@2cda5197`
- **Co-builds-on:** `/opt/start/arch/inkling_2_mini`, `sr-03/exp08-a60m-inkling2-unloop18-fourier-fa3-boundfull@7a152b26`, `sr-72/d-inkling-fourier`, `sr-07/exp07-a60m-inkling2-18l-fl3-msar12-argslse0@ad98e0c9`, `sr-16/d-inkling-static-sconv@759889d2`, `sr-56/d-attnres-squeeze@3e3276d`, `sr-21/exp06-cursor-antiloop@04c87c5`, `sr-25/reposqrt-lse0@cc36bcc`
- **Campaign / Group:** `nanotb` speedrun — **Group B: Data Efficiency** (`pure_static=True`, `test_time_adaptation=False`, `0` `/data/dev` reads, `0` hardcoded subset/tool/field/path/language names per `README.md §1.2`)

## Summary of Verified Upgrades over `exp12`

1. **Exact Smoothed Micro-Averaged Proportional Window Sampling (`prop_exact`, `alpha=0.15`) — Group B Data-v3 (`git-bug 35f29c2`)**
   - Because `dev_bpb_tool_args` is micro-averaged across all supervised `<tool_args>` bytes, uniform window selection under-samples arg-dense trajectories while Best-of-K order-statistic sampling ($p(w) \propto F(w)^{k-1}$) distorts the target measure nonlinearly.
   - Sampling windows proportionally to $p(w) \propto n_{\text{args}}(w) + 0.15 \cdot \max(1, \bar{n})$ across main (`data_utils.py`), cooldown (`data_utils.py`), and streaming extra (`extra_stream.py`) aligns training FLOPs with the exact Bayes-optimal micro-averaged target measure while preserving positive support on context-only windows.
   - **Controlled MultiLang OOS Ablation (`exp13a`, 8 arms × 3 seeds = 24 runs, 72 unseen repo docs `45 Py + 27 ML`, 0 `/data/dev` reads):**
     - `D3_prop_exact`: **`1.94293`** vs `D0_exp12_base` (`argdense_k=3`): `1.98779` (**`-0.04487 BPB`**, **`3/3` seeds**, **`47/72` docs**, `#1 Py 1.8514`, `#1 ML 2.0835`, **8× lower seed std** `0.0032` vs `0.0267`).
   - **Controlled Follow-Up (`exp13b`, 6 arms × 3 seeds = 18 runs):**
     - `P4_prop_exp55` (`prop_exact` in main/extra/cool + DSIR-13 `extra_p=0.55`): **`1.93052`** (**`-0.01134 BPB` vs `P0`, `-0.05727 BPB` total vs `exp12`**, `#1 Py 1.8294`, `#1 ML 2.0857`).

2. **All-18L Orthonormal DCT-II Split-Band FlashAttention-3 + Boundary-Aligned Full-32K (`Full@[3, 9, 15]`)**
   - Integrates `inkling_attn_fourier.py` + `inkling_split_band_attn.py` (`fourier_rel_near=64, fourier_rel_freqs=32`): exact 64-tap near-band Triton kernel + 32-mode orthonormal DCT-II mid-band `[64, 1024)` SM90 FA3 (`hd=128`) + far-band `[1024, 32768)` SM90 FA3 (`hd=64`), with exact `projected_rel_proj` CPU parity and automatic one-time BF16 fwd+bwd numerical self-check.
   - Proven on 8×H100 by `sr-03` (`nanotb/399`, `0.14028` @ `5,994` steps, `+25%` step rate over `SPLIT_FAR`-only).
   - Paired with `n_layers_per_attn_res_block=3` (6 blocks, `nb <= 6 -> kp = 8` zero-spill `inkling_attnres`), `full_attn_offset=3` (`Full@[3, 9, 15]` immediately after `BlockAttnRes` boundaries), `DenseVE-b3` on boundary layers `[0, 3, 6, 9, 12, 15]` (Zhou et al. 2024, `arXiv:2410.17897`), `SublayerScale(2.0, 0.5)`, `SmearGate`, `stage3_double=0` (`~5,950` constant-262K steps -> `0.995` ep main, `0.62` ep cool, `0.52B` fresh DSIR-13 extra), and frozen corpus-size-invariant `mpt=8.0` `RepoSqrt ArgsOnly-LSE0` `head_bias`.

## Citations
- Xie et al. (2023), *Data Selection for Language Models via Importance Resampling (DSIR)*, `arXiv:2302.03169`
- Zhou et al. (2024), *Value Residual Learning for Alleviating Attention Concentration in Transformers*, `arXiv:2410.17897`
- Muennighoff et al. (2023), *Scaling Data-Constrained Language Models*, `arXiv:2305.16264`
- Hägele et al. (2024), *Scaling Laws and Compute-Optimal Training Beyond Fixed Training Durations (WSD)*, `arXiv:2405.18392`
