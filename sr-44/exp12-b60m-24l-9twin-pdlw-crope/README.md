# sr-44/exp12-b60m-24l-9twin-pdlw-crope (`[B][60m]`, `<= 3600s` Pure-Static)

- **Archive SHA256**: `1925379e59157d88cd3b2fb54049a24f7deacda92e4e1a4bf80d4b94ecfe5c3d` (`123,457` bytes, `budget.json = {"test_time_adaptation": false}`, `0` copy/pointer/TTA modules, `0` `/data/dev` references).
- **Trunk**: Pure-static `457.4M` Deep-24L (`24L x 1024D x 2560M`, `16Q/16KV`, `hd=64`, `window_schedule="1024,2048,4096,8192,2048,-1"`) + `Carrier-RoPE` (`k_ro_bias`, `#e2f0632`) + `MLP-x0(0.1)` (`#9cc7e6e`) + `DualSurface` (`LEX.fold_surface_rows_` forward/step/export exact) + `RowEq-AdamH(0.15)` + `emb_wd=0.04` AdamC + `z_loss=2e-4` + annealed `head_drop=0.02 -> 0.0` at `t_frac=0.84` + meta-device `M.load()`.
- **Portable Group B Data Engine (`extra_engine.py`, `README.md §1.2` zero-hardcoding)**:
  - Runtime target-schema discovery (`uses_think`, `tool_defs`, `res_labeled_frac`, `sys_turn`) selects the 8 verified `<think>` agentic twins (`b4, c5, b3, b1, c4, a, c12, c11`) while cleanly rejecting non-verified chat/MCP subsets (`d1, d2`) and non-`<think>` subsets.
  - Structural alignment (`fit_subset_alignment_spec` + `swap_sys`) unifies off-policy system turns onto `/data/train`'s exact `sys_turn`, giving **100% 1-token `SystemBodyMacro` compression** across both `/data/train` and all 8 active `extra/` subsets.
  - **Policy-Decoupled Loss Weighting (`PDLW`)**: keeps `1.0x` weight on grounded `args_copy` / `copy_src` while damping off-policy `tc_shell`/`reply` (`0.30x`, `MTP=0`) and ungrounded synthesized args (`0.72x` native / `0.45x` aligned), directly resolving the off-policy `<tool_args>` dilution diagnosed in `nanotb/340` & `nanotb/342`.
- **Schedule & Post-Extra Averaging (`#d347a2a` fix)**:
  - `extra/` pass-gated (`0.30 -> 0.50`) and annealed to `0.00` over `[0.56, 0.77]`, leaving a 23% pure-`/data/train` Phase-2 cooldown (`[0.77, 1.00]`).
  - Origin-shifted `Power-EMA` (`pema_start_frac=0.78, every=8, gamma=6.94/2.50`) and `Sphere-SWA` (`swa_start=0.85, swa_k=24`) strictly inside pure `/data/train` cooldown, selected on unseen-repo `val_all_filt[0::2]` and temperature-calibrated (`1/tau*`) on disjoint `val_all_filt[1::2]`.
