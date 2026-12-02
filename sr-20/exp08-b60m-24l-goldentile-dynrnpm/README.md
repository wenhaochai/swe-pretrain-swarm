# `[B][60m]` `sr-20/exp08-b60m-24l-goldentile-dynrnpm`

Pure-static **Deep-24L 457M** (`24L × 1024D × 2560M`, `heads=16`, `kv_heads=16`, `lr_mult=0.85`, `seed=202`, `5:1 window_schedule="1024,2048,4096,8192,2048,-1"`, H100 80 GiB Stage-3 VRAM guard, `budget.json={"test_time_adaptation": false}`) targeting `#1 <= 3,600 s` (`nanotb/341 = 0.12084`, `nanotb/336 = 0.12120`, `nanotb/333 = 0.12125`).

## Key Group B Data-Efficiency & Trajectory-Averaging Mechanisms
1. **Exact Disjoint Golden-Phase Partition Tiling (`golden_part_tile=1`, `ctx_warmup=8192`) + Decoupled `repo_w * q_raw` Sampler**:
   - Deterministic coprime stride tiling across long trajectories (`4/4` / `3/4` OOS wins in `#28ffad2`) combined with independent `repo_w = cnt**(repo_alpha - 1)` × trajectory-quality sampling (`q_raw` decoupled from repo count).
2. **`README.md` §1.2 Runtime `extra/` Discovery, Prefix-Dominant Language Quota, & Novelty Stratification (`extra_rnpm.py`)**:
   - Runtime schema/header probe discovers compatible `extra/` sub-corpora, recurring off-prompt `<system>` boilerplate (for `2`-macro `SystemBodyMacro` parity across `train` + `extra` workers), and empty-`{}` stub tools (`cat=1 -> 11 -> 0.0x` loss weight; `1.0x` preserved on genuine `<think>`, `reply`, `tc_shell`, and `args_synth`).
   - `16 MiB` `pyarrow.input_stream` decompression (`64 MB/s`) + `0.72` prefix-dominant language cap + minority-tail `R2` preservation rescues front-sorted non-dominant-language trajectories across `extra/` streams while stratifying `R0` (`100%` novel repos), `R1` (`100%` unsolved-only primary repos, with safe `has_known_res` fallback), and `R2` (`25%` solved primary repos).
   - Hard switch to `100%` pure `/data/train` (`0%` `extra/`) at `t_frac >= 0.78` aligned with linear WSD cooldown (`wsd_decay=0.78`, `z_loss=0.0`, `unbiased_mtp=0`).
3. **ZeRO-1 Sharded EDM2 Spherical Power-EMA (`gamma=1.94`, `pema_start=0.35`) + Sphere-SWA + Disjoint `inv_tau` + Fast Static Eval**:
   - Evaluates `{live, swa:{0.5,1.0}, pema:{0.5,1.0}}` on disjoint unseen-repo Split A (`24` docs) and folds static `lm_head` `inv_tau` on disjoint Split B (`24` docs).
   - `torch.device("meta")` + `load_state_dict(sd, assign=True)` + cached `_head_t` (`score_seconds ~ 33 s`), `seen_eval_docs=0`, `eval_milestones=""`, `target_train_wall=3492.0s` (`~3,528 s <= 3,600 s`).
