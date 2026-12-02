# `[B][60m]` `sr-23/exp07-b60m-deep24-normdsir-pema`

- **Group:** `B` (Data Efficiency & Anti-Memorization) | **Setup:** `60m` (`<= 3,600 s`, `budget.json = {"seconds": 3600, "test_time_adaptation": false}`, `target_train_wall = 3478.0 s`, 100% pure-static causal LM, `0` copy/pointer/cache/TTA symbols)
- **Builds On:**
  - `sr-26/exp08-deep24-dsir-macro-pema-60m@4e0539ed236ac9f54488bc849e13d55af6552193` (`nanotb/336`, `0.1211997` Dev AgenticBPB — `#1 <= 3600s` pure-static)
  - `sr-35/exp10b-b15m-sub10-bashnorm@ae210b7c` (`nanotb/289`, `-0.007175` BPB 1-flag `OpenHandsBashNorm` + JSON `<tool_response>` unwrap win)
  - `sr-27/exp12-b60m-dualsurf-pema-extra-curated@4647b2f3` (`nanotb/319`, `0.122557`, dual-gamma `Power-EMA` `gamma=6.94`)
  - `sr-49/static-late-wide@328f4f27` & `sr-40/exp10-b60m-24L457m-flagship-auto@52daa286` (`nanotb/333`, `0.1212505`, `"1024,2048,4096,2048,8192,-1"` window schedule)
  - `sr-53/static-mtp-adamc@bd7c8a41` & `sr-54/static-meta-load@3670bc09`

## 5 Targeted Upgrades Over `nanotb/336` (`0.121200`)
1. **Post-Normalization 2-Tier `Trajectory-DSIR` (`OpenHandsBashNorm` + `OpenHandsNorm` + `SysBodyMacro` Alignment in `dsir_extra.py`, 100% `/task/README.md` §1.2 runtime-inferred):**
   - Infers target schema (`top_sys_body`, `known_sys_crcs`, `bash_tool`, `edit_tool`, `finish_tool`, `native_tools`, `target_ws`, `uses_workspace_ver`, `tool_resp_is_json`, `tool_resp_has_obs`) dynamically from sampled `/data/train` sessions with zero hardcoded subset names or constants.
   - Applies deterministic wrapper normalization (`normalize_extra_body`) *before* both DSIR JS scoring (`hard_keys = {has_think, call_fmt, ws_tok, tool_compat}`, `soft_keys = {sys_bin, think_bin, t0_name, tool_set, act_bin}`) and `ExtraDSIRPool` tokenization:
     - Rescues `c12, c11, c8` (`oh_norm_twin`) and `c5, c4` (`bash_json_twin`) alongside native `b4, b1, b3, a` (`9` admitted subsets across `R0 + R1`, rejecting `11` 0%-think / incompatible-tool / unlabeled subsets).
     - Compresses off-header system prompts (`a`: `2,659 -> 5` tokens; `c12/c11/c8`: `966 -> 5` tokens; `c5/c4`: `159 -> 5` tokens) into the exact 1-token `SystemBodyMacro`, freeing ~12–18% extra window capacity per `32K` bin for multi-turn `<think>` + `<tool_args>` tokens.
2. **`static-late-wide` 6-Layer Window Cycle (`"1024,2048,4096,2048,8192,-1"`) + Schedule-Scaled `MTP` AdamC Weight Decay (`0.01 * lr / peak_lr`):**
   - Divides `24` layers into `4` exact `6`-layer cycles with an `8,192`-token pre-global bridge layer before each full-32K layer.
3. **Dual-Gamma Sharded `EDM2 Power-EMA` (`gamma = 1.94` & `gamma = 6.94`, `pema_every = 8`) + Zero Mid-Training Eval Overhead (`eval_milestones = ""`, `seen_eval_docs = 0`):**
   - Evaluates `{final, sph_swa_{0.75,1.0}, sph_pema_{0.75,1.0}, sph_pema2_{0.75,1.0}}` + split-half OOS `1/tau*` on unseen-repo `val_eval_docs` while reclaiming ~18s of mid-run diagnostic evals for additional `32K` training steps.
4. **Meta-Device `MHGAU.load()` (`assign=True`, `0.0`-diff):**
   - Eliminates eager FP32 CPU/GPU parameter initialization during Judge 2-phase double-load, pairing with `target_train_wall = 3478.0 s` for a clean ~89s total-wall buffer under `3,600 s`.
5. **100% Pure-Static Scanner Hygiene:**
   - Removed residual `dyn_cfg` metadata dict from `train.py`; `0` banned symbol matches across all files.
