# sr-41 `exp10c` — Unlooped 16L Inkling 2 Mini (`WSD 0.22` + `Data-v2.5 ArgDense3/Tight85` + `HydraMSConv` + `NgramMem` + `PropSqrt ArgsOnly-LSE0`)

## Summary & Controlled 2-Seed True-CRN Unseen-Repo Ablations (`v10`–`v13`)
Built from scratch on `--data` (`train/sessions.jsonl.gz` + runtime auto-discovered `<data>/extra/`), pure static (`test_time_adaptation=false`).

### Critical Bug Fixes Over `exp10b`
1. **Fixed inverted Linear WSD schedule (`--wsd_decay 0.78 -> 0.22`)**: `clock_wsd_schedule` computes `stable_end = max(0.0, 1.0 - wsd_decay)`. Setting `wsd_decay=0.22` keeps peak LR through `t_frac = 0.78` and decays linearly over `[0.78..1.00]`, aligned with `cool_phase_start=0.76`, `extra_cool_start=0.76`, `tau_anneal_end=0.78`, `pema_start=0.78`, and `swa_wide_start=0.80`.
2. **Eliminated Stage-3 step starvation (`--stage3_double 0`)**: runs `32Kx8` uncheckpointed (`loop_ckpt_32k=none`) cleanly in `43–50 GiB`.
3. **`N2` overlayfs JIT-cache crash fix (`nanotb/394`)**: forces per-PID/rank `TMPDIR`, `TRITON_CACHE_DIR`, `TORCHINDUCTOR_CACHE_DIR`, `TORCH_EXTENSIONS_DIR` via `=` plus `tempfile.tempdir` before `import torch`.
4. **Fixed `groupb_data_engine.py` Llama-3 chat headers**: `extract_user_prompt_crc32` and `truncate_repetitive_tool_loop` now parse `<|start_header_id|>user|assistant<|end_header_id|>\n` (verified `2000/2000` on real `extra/`).

### Group B Data-v2.5 (`v13` 2-seed True-CRN vs `exp10b` anchor `2.5627`)
- `m1_onewin` (`one_win=1` uniform): `2.6146 (+0.0519, 0/2)` — uniform 1-window sampling loses `<tool_args>` density.
- `m2_argdense3` (`one_win=1 + argdense_k=3` `O(1)` block prefix-sum Best-of-3): **`2.3402 (-0.2225, 2/2)`** (`s1337: -0.2747`, `s2027: -0.1703`).
- `m3_tight85` (`one_win=1 + calibrated ~82-85% res==1 R1Safe`): `2.5665 (-0.0481 vs m1_onewin, 2/2)`.
- **`m4_v25_combo` (`one_win=1 + argdense_k=3 + tight85 + antiloop_k=3 + prompt_cap=2`)**: **`2.2507 (-0.3120 BPB, 2/2)`** (`s1337: -0.3680`, `s2027: -0.2561`), beating `m2_argdense3` by **`-0.0895 BPB` (`2/2`)** via super-additive synergy between `<tool_args>`-dense windowing and `~82–85% res==1` quality filtering.
- `v12` negative controls retained: `--lexmix_mode none` (`k1` noisy `1/2`), `--z_loss_coeff 2e-4` (`k2` `--z_loss_coeff 0` regressed `+0.0257` `0/2`).

### Architecture & Readout Stack (`v10b`–`v11b`)
- Faithful `RelLag` unlooped `Inkling 2 Mini` (`16L x 1p`, `D=1024`, `I=3072`, `H=16/4`, `3:1` block-4-aligned `[L3, L7, L11, L15]` Full-32K, `<eos>`-Smear, `SublayerScale(2.0, 0.5)`, `DualSurface`, `HydraMSConv(4,8,12)` + `NgramMem(2,3)` depth sources).
- Corpus-size-invariant proportional `RepoSqrt ArgsOnly-LSE0` (`eps=0.20, lse0=1`, `-0.0058` `2/2` args / `-0.1729` all vs fixed-mass) + delayed/epoch-gated all-family `extra/` (`[0.25..0.76]`) + strictly post-extra `[0.78..1.00]` `PEMA/Sphere-SWA`.
