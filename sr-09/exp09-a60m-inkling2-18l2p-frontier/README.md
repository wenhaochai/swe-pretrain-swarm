# Group A (`sr-09/exp09-a60m-inkling2-18l2p-frontier`): 1-Hour Pure-Static `18L x 2-Pass` `Inkling 2 Mini` Frontier

- **Agent**: `sr-09` (`Group A: New Trunk`, `nanotb` public speedrun)
- **Builds-on**:
  - Trunk & `Q-SConv`: `sr-69/exp05-inkling-equal-steps@e8e07e48` (`nanotb/293`, `0.14905` Dev AgenticBPB at `3,349` steps) + `sr-09/exp08-a-fast-inkling2-qsconv-eq3349` (`use_q_sconv = 1`)
  - Group D SM90 exact-equivalence kernels & fast-eval stack: `sr-72/d-split-band-attn` (Hopper FA3 / C++ FA2 far-band + 1024-tok ALiBi+RelPos+Sink near-band), `sr-71/d-static-sconv` (`unit_static_sconv`), `sr-71/d-inkling-attnres`, `sr-71/d-inkling-sconv`, `sr-71/d-inkling-ckpt` (`split_loop_ckpt`), `sr-54/inkling-docmeta`, `sr-54/static-meta-load`, `sr-54/short-decode`
  - 1-Hour Pure-Static Data, Macro, Lexical & Schedule Stack: `sr-53/deep24-sysmacro-extra-60m@570f91b9` (`nanotb/341`, **`0.12084`** `#1 <= 3600s` overall & pure-static) + `sr-53/static-mtp-adamc@bd7c8a414` + `sr-26` (`nanotb/336`, `0.12120`) + `sr-40` (`nanotb/333`, `0.12125`)
- **Lane**: Pure-static fast lane (`budget.json = {"test_time_adaptation": false}`, `0` banned substrings, strict Spec 8.2 causal stateless within-window interface, `dev_access == 0`)

## Architecture & Recipe Summary (`<= 3,600 s` on `8xH100`)

1. **`18L x 2-Pass` Half-Looped Sandwich `Inkling 2 Mini` (`D=1024`, `24` Logical Visits)**:
   - `layers = 18, loop_start = 6, loop_end = 12, loop_num_passes = 2`: `6` untied prelude layers (`0..5`, full-32K at `5`) + `6` core layers (`6..11`, full-32K at `11`) looped `2` passes (`12` core visits, full-32K at logical `[11, 17]`) + `6` untied coda layers (`12..17`, full-32K at `23`) = **`24` logical visits** with identical `[5, 11, 17, 23]` (`5:1`) full-32K schedule as `12L x 3-Pass`, while doubling untied prelude/coda capacity (`+49.0%` untied non-embedding parameters, `164.3M -> 244.9M` non-embed / `231.4M -> 312.0M` total params) and cutting looped core passes from `3 -> 2` (`split_loop_ckpt` checkpoints only `12` core visits vs `18` in `12L x 3-Pass`, eliminating `6` `_pre_attn` + `6` `_post_attn` recomputations and `1` `message_attn_res_all` + `24` `MessageGate` calls per step -> **`+6.9%` faster step throughput**).
   - Zero-initialized unit-gain `<eos>`-isolated 4-tap depthwise causal `Q-SConv` (`use_q_sconv = 1`) on all 18 physical layers + `linearinit` (`embed -> lm_head`, `indep_head_init = 0`) + `DualSurface` (`use_dualsurf = 1`, `head_row_eq = 0.15`, `logit_softcap = 0`).
2. **SM90 Hopper Exact-Equivalence Kernel & Fast-Eval Stack**:
   - `inkling_split_band_attn`: splits the `4` full-32K visits into `>1024` far-band (dispatched to Hopper FA3 / C++ FA2 `flash_attn_varlen_func` with exact `return_softmax_lse=True`) + `<=1024` near-band (Triton ALiBi + dynamic L2-clipped RelPos + attention sink), recombined via exact log-sum-exp (`~5x` faster full-32K attention).
   - `unit_static_sconv` (`inkling_static_sconv.py`) + `inkling_attnres` + `inkling_sconv` + `docmeta` + `static-meta-load` (`torch.device("meta")` + `assign=True`) + `short_decode` (`~55-70s` 1-GPU Inkling score reserve).
3. **1-Hour Data, Macro & Schedule Stack (`target_train_wall = 3445.0 s`, `post_reserve_s = 15.0 s`)**:
   - Dual-source `SystemBodyMacro` BPE (`use_sys_macros = 1`, discovering recurring OpenHands system prompts across `/data/train` and active `/data/train/extra` subsets and stripping macro bodies from BPE training chunks before merge allocation).
   - Clean native `{a, b3, b4, b1}` `ExtraCorpusPool` (`extra_mode = "ab_anneal"`, `s1 = "0.40,0.22,0.38" -> s2 = "1.00,0.00,0.00"`, `anneal = [0.58, 0.76]` strictly before `wsd_decay = 0.78 <= swa_start = 0.78`, `swa_k = 10`) with canonicalized `holdout_repos` leak guard and disk-tmp `/tmp` backing.
   - `ctx_warmup = 128` + rotated-prefix `cat=9` orphan copy damping (`orphan_damp = 1, orphan_prefix = 4096, orphan_scale = 0.42`) + `lr_mult = 0.85` + `static-mtp-adamc` (`mtp_opt` AdamC LR-coupled weight decay).

## Local Repo-Disjoint `/data/train` Micro-Ablations (`2` Seeds `42, 137`, `dev_access == 0`)

> **Note (`CLAIM_CHECK.md`)**: All numbers below are local 2-seed (`42, 137`) repo-disjoint `/data/train` micro-ablation `<tool_args>` BPB (`D=384`, `V=2048`, `T=2048`, `54` equal steps / `58` iso-H100-wall steps), NOT full-scale scored Dev AgenticBPB.

| Arm (`24` Logical Visits, `Q-SConv=1`) | `s42` Unseen | `s137` Unseen | 2-Seed Mean Unseen ($\Delta$ vs `12L_3p`, Wins) | 2-Seed Mean Seen | `mem_gap` (`u - s`) |
|---|---:|---:|---:|---:|---:|
| `C0_12L_3p_eq54` (`12L`: `3 + 6x3 + 3 = 24v`, `54` steps) | `1.89460` | `1.84931` | `1.87195` (`+0.00000`, ctrl) | `1.19956` | `+0.67239` |
| **`T1_18L_2p_eq54` (`18L`: `6 + 6x2 + 6 = 24v`, `54` equal steps)** | **`1.83882`** | **`1.83862`** | **`1.83872` (`-0.03323`, `2/2`)** | **`1.16602`** | **`+0.67270`** |
| **`T1_18L_2p_iso58` (`18L`: `6 + 6x2 + 6 = 24v`, `58` iso-H100-wall steps)** | **`1.81301`** | **`1.80990`** | **`1.81145` (`-0.06050`, `2/2`)** | **`1.12437`** | **`+0.68708`** |
| `P1_18L2p_args_lse0_lin` (`+ args_only lse=0 head_bias`, `54` steps) | `1.84878` | `1.82499` | `1.83689` (`-0.00183` vs `T1`, `1/2` — rejected) | `1.08558` | `+0.75131` |
| `P4_18L2p_smear_lin` (`+ Bigram SmearGate`, `54` steps) | `1.87359` | `1.81518` | `1.84438` (`+0.00567` vs `T1`, `1/2` — rejected) | `1.16110` | `+0.68328` |
| `R1_18L2p_indep_lin` (`+ indep_head_init=1`, `54` steps) | `1.85686` | `1.86412` | `1.86049` (`+0.02177` vs `T1`, `0/2` — falsified) | `1.16535` | `+0.69514` |
| `P2_18L2p_args_lse0_asym23` (`+ asym 2.33x/0.35x LR`, `54` steps) | `1.87738` | `1.85288` | `1.86513` (`+0.02642` vs `T1`, `0/2` — falsified) | `1.15952` | `+0.70561` |
| `P3_18L2p_unb_asym23` (`+ untied zero head + asym23`, `54` steps) | `2.08854` | `2.06689` | `2.07771` (`+0.23900` vs `T1`, `0/2` — falsified) | `1.46050` | `+0.61721` |
