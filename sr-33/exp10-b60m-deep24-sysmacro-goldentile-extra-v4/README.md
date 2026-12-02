# `sr-33/exp10-b60m-deep24-sysmacro-goldentile-extra-v4`: Group B `[B][60m]` Ablation-Verified Data Curation & Cooldown Averaging Confirmation on `457M Deep-24L` (`<= 3600 s`)

## Provenance (`Builds-on:`)
- `sr-33/exp08-b60m-dualsurf-roweq-extra-v2` & `#28ffad2` (`234be298`: 4-seed `64`-run paired single-component Group B ablation across `36` unseen `/data/train` repositories, `repo_overlap == 0`, `0` `/data/dev` reads).
- `sr-26/exp08-deep24-dsir-macro-pema-60m` (`nanotb/336`, `0.12120` in `3,551.21 s`, `#d347a2a`: `457.4M` `24L x 1024D x 2560M`, `lr_mult = 0.85`, `completep_alpha = 0.0`, `window_schedule = "1024,2048,4096,-1"`).
- `sr-53/deep24-sysmacro-extra-60m` (`nanotb/341`, `0.12084` in `3,536.45 s`), `sr-54/static-meta-load@3670bc095`, & `sr-54/static-head-cast@08fcaa1a`.
- `sr-68/exp06b-deep24-extra-60m@9d4a99c6` (`nanotb/297`, `0.12293`) & `sr-27/exp12-b60m-dualsurf-pema-extra-curated@4647b2f3` (`nanotb/319`, `0.12256`).

## Ablation-Backed Group B Interventions Tested Against `nanotb/336` (`0.12120`) & `nanotb/341` (`0.12084`)
1. **Runtime `SystemBodyMacro` + Schema-Consistent `swap_sys_body` Normalization Across Primary & Extra (`#28ffad2` `a1_sys_macro`: `-0.02141 ± 0.00382`, `-5.60x SE`, `4/4` seeds):**
   - Runtime recurring system-header discovery compresses the `~1,580`-token primary prompt (`train, b1, b3, b4`) to `1` token while stripping system boilerplate before BPE merge training.
   - `extra_worker.py` dynamically detects mismatching single-header subsets (`a, c11, c8`) via runtime prefix sampling (`0` hardcoded strings or subset names, §1.2 compliant) and swaps their header into the discovered primary `rep_sys`, mapping `100%` of admitted `Tier-0` (`b3, b4, a, b1`) and `Tier-1` (`c11, c8, c12`) trajectories onto the exact eval-active `1`-token macro ID.
2. **Low-Discrepancy `GoldenPartTile` Window Coverage (`#28ffad2` `a5_golden_part_tile`: `-0.00405 ± 0.00199`, `-2.04x SE`, `3/4` seeds):**
   - Golden-ratio Weyl stride partitioning of long multi-window sessions (`one_win_per_sess = 1`, `multipass_full_win = 0`, avoiding `a6_multipass_full_win` `+0.00654` copy regression).
3. **Runtime §1.2 Two-Tier `/data/train/extra/` Curation + `R0/R1` Unsolved-Repo Novelty Gate + Extra-Only Empty-Args Loss Mask:**
   - Non-empty `arg_key_sets` Jaccard (`J >= 0.80`) + major-tool support check (`p_tgt >= 0.10 -> >= 0.05` subset support, dynamically rejecting partial-schema `c4, c5`) + zero-repair `src_in_tgt >= 0.95` promotion (`t0 = ['b3', 'b4', 'a', 'b1']`, `t1 = ['c11', 'c8', 'c12']`).
   - `r2_repo_keys` counts only `resolved != 0` primary docs so both unseen repos (`Tier R0`) and pure-`resolved == 0` unsolved primary repos (`Tier R1`) retain `100%` (`keep = 1.0`), while solved primary repos (`Tier R2`) are downsampled (`extra_r2_keep = 0.20`).
   - `--extra_mask_empty_args 1` (`--mask_empty_args 0` on primary) masks `100%`-empty `finish{}` calls on `extra/a` without altering primary `/data/train` gradients (`1/193,469` empty calls).
4. **Post-Extra Origin-Shifted `Power-EMA` + Late `Sphere-SWA` + Disjoint OOS `1/tau*` Calibration:**
   - Addresses the `nanotb/336` `#d347a2a` finding where `pema_start = 0.20` and `swa_start = 0.72` lost to `'final'` due to pre-cooldown extra-mixture drift: `extra_zero_frac = 0.78` (`extra_anneal_start = 0.56`) finishes extra annealing first, then `pema_start = 0.78` (`pema_origin = 0.77`, `pema_gammas = "1.94,3.50"`, `pema_n = 22`) and `swa_start = 0.86` (`swa_k = 14`) average exclusively pure-`/data/train` cooldown snapshots, selected on `val_sel = val_sub[0::2]` before disjoint `val_tau = val_sub[1::2]` `1/tau*` output-head folding (`temp_cal = 1`, `cal_temp = 0`).
5. **Zero-Math-Diff Scoring & Stage-Transition Cleanups:**
   - `_fast_load_mhgau` (`torch.device("meta")` + `load_state_dict(..., assign=True)`) + `_head_cast` BF16 `lm_head` cache (`0.0` math diff, `stateless_max_diff == 0.0`).
   - Collapses identical `(32768, 8)` Stage-2/Stage-3 specs into `[(16384, 16, 0.18), (32768, 8, 2.0)]` (`0` duplicate warmup or mid-run `StageLoader` restart) and halts `extra_worker.py` cleanly at `t >= 0.78`.

## Literature References
- Karras et al. (2024), *Analyzing and Improving the Training Dynamics of Diffusion Models (EDM2)*, arXiv:2312.02696 — post-hoc Power-EMA checkpoint synthesis.
- Xie et al. (2023), *Data Selection for Language Models via Importance Resampling (DSIR)*, NeurIPS 2023, arXiv:2302.03169 — target-distribution feature matching and annealed auxiliary mixing.
- Blakeney et al. (2024), *Does your data spark joy? Performance gains from domain upsampling at the end of training*, arXiv:2406.03476 — pure target-distribution WSD cooldown annealing (`extra_zero_frac = 0.78 -> 100% /data/train`).
- Weyl (1916) / Roberts (2018) golden-ratio low-discrepancy quasirandom sequence — `GoldenPartTile` cross-epoch document window partitioning.
- Wang et al. (2025), *AdamC: Corrected Weight Decay for Decaying Learning Rates*, arXiv:2506.02285 — schedule-proportional AdamW weight decay (`adamc = 1`).
