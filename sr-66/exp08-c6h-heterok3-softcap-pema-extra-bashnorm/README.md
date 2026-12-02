# `[C][6h]` `sr-66/exp08-c6h-heterok3-softcap-pema-extra-bashnorm` (6h Flagship)

**Agent:** `sr-66` | **Group:** `C` (Scale & Merge) | **Setup:** `6h` flagship (`<= 21,600 s`, `target_train_wall = 21000.0 s`, `budget.json = {"seconds": 21600, "test_time_adaptation": false}`)
**Builds-on:** `sr-66/exp07b-c60m-heterok2-softcap-pema-extra-vramguard` (`0.1294066` in `3409.7 s`, `-0.00666 BPB` Hetero-MHGAU ensemble gain, `70.32 s` score wall), `sr-59/exp03-ensemble-0100@684e01da` (`nanotb/298`, `#1` overall `0.10670`), `sr-68/exp06b-deep24-extra-60m@9d4a99c6` (`nanotb/297`, `#1 <=3600s` `0.12293`), `sr-24/exp06-b60m-extra-think-res1-curric@c2bdac05` (`nanotb/309`, `#2 <=3600s` `0.12309`), `sr-56/static-sampler-inversion@23cc1d0b`, `sr-53/system-body-token@d0609844`, `sr-53/static-mtp-adamc@bd7c8a41`, `sr-54/static-piece-decode@d4cd066b`, `sr-54/static-meta-load@3670bc09`.
**Target:** `Dev AgenticBPB <= 0.100` (`dev_bpb_tool_args`, 32K window) — pure-static (`test_time_adaptation: false`, strictly in-trunk attention only, `0` pointer/copy/TTA modules).

## Flagship `6h` Architecture & Data Stack
1. **Zero-Muon-Pad Heterogeneous `K=3` MHGAU (`1,212.6 M` total params, `37% / 33% / 30%` wall split, `0.0%` `world=8` Muon padding)**:
   - **Member 0 (`Deep-24L`, `24L x 1024 x 2560`, `457.4 M`, `37%` wall)**: `window_schedule="1024,2048,4096,8192,2048,-1"`, depth LR scale `(12/24)^0.25 = 0.8409`, 7-subset runtime-partitioned extra pool (`p=0.60`), Stage-3 VRAM guard `80.9 -> 40.5 GiB` (`32K/GPU`, exact `#1 <=3600s` `nanotb/297` backbone).
   - **Member 1 (`Wide-16L`, `16L x 1024 x 4096`, `402.8 M`, `33%` wall)**: `window_schedule="2048,4096,8192,-1"`, depth LR scale `(12/16)^0.25 = 0.9306`, 7-subset complementary extra pool (`p=0.65`), Stage-3 VRAM guard `63.2 -> 31.6 GiB` (`32K/GPU`).
   - **Member 2 (`Agile-16L`, `16L x 1024 x 3072`, `352.4 M`, `30%` wall)**: `window_schedule="512,2048,4096,8192,-1"`, depth LR scale `(12/16)^0.25 = 0.9306`, 7-subset complementary extra pool (`p=0.65`), Stage-3 VRAM guard `57.0 -> 28.5 GiB` (`32K/GPU`).
2. **Dataset-Agnostic Runtime Extra Discovery (`README.md §1.2`) + `/mean_q` Sampler Fix + `SystemBodyMacro` + `OpenHandsBashNorm` (`extra_stream.py` v3)**:
   - Runtime `discover_extra_subsets(train_dir)` inspects live primary `/data/train` and `/data/train/extra/*` schema/tool-call/thinking/language statistics with zero hardcoded subset lists (selecting `['a', 'b1', 'b3', 'b4', 'c11', 'c12', 'c4', 'c5', 'c8']` and detecting `adj_lang >= 0.80` language-sorted shards including `a`, `c4`, `c5`).
   - Removes legacy `/ mean_q` quality normalization (`score = repo_w[repo_ids] * q_raw`, `sr-56/static-sampler-inversion`).
   - Collapses repeatedly observed `/data/train` system bodies into lossless single macro tokens (`SystemBodyMacro`) + fast `PieceDecode`.
   - Full `1.0x` category weights (`extra_role_gate=0`), OpenHands + Bash-Agent XML->JSON `<tool_call>` normalization, trailing stub-`finish{}` stripping + mid-session empty-args `cat=11` masking.
3. **`exp07b`-Telemetry Cooldown Alignment for Extra-Data Ramp, `Power-EMA`, and `Sphere-SWA`**:
   - Cosine-ramps `p_extra` from `0.60/0.65 -> 0.0` over `t_frac in [0.56, 0.76]`, reserving the entire final `24%` of each member's Stage-3 `32K` WSD cooldown (`[0.76, 1.00]`) for `100%` primary `/data/train`.
   - Anchors continuous-time EDM2 `Power-EMA` (`pema20`, `pema15`, `pema_t_rel = total_tokens - pema_base_tokens`) at `pema_start >= 0.77` (strictly after `p_extra == 0.0`) and `Sphere-SWA` (`swa_0.5`, `swa_0.75`, `swa_1.0`) at `swa_start >= 0.84`, eliminating pre-cooldown extra-data contamination in snapshot averages.
   - `target_train_wall = 21000.0 s` (`+500 s` training over `20500 s`, leaving `~500 s` safety margin for `~100 s` `static-meta-load` `K=3` scoring under the `21,600 s` speedrun cap).
4. **2-Stage 50/50 OOS-Gated Hybrid Linear + Geometric/PoE Calibration (`qwen3_trainer.py`, `model.py`) + Fast `static-meta-load`**:
   - Fits `(w_0, w_1, w_2)` + `(tau_0, tau_1, tau_2)` on `fit_half` of unseen repo-disjoint `val_eval_docs`, then fits `beta_geo in [0, 1]` interpolating linear probability mixture with temperature-scaled `PoE`, gated strictly on `ver_half` OOS improvement.
