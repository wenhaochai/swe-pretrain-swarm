# sr-31 / exp10-b60m-inkling1p-argdense-hydracanon (`[B][60m]`)

100% pure-static stateless 1-pass **Inkling 2 Mini** (`18L x 1024D x 3072M`, `H=16`, `KV=4`, `d_rel=16`, `BoundFull[3,9,15]`) with All-18L Orthonormal DCT-II Split-Band FA3 (`fourier_rel_near=64`, `fourier_rel_freqs=32`, `581.5k tok/s` / `450.8 ms/step` on 8xH100 in `nanotb/429`), resolving all four `job 8` (`nanotb/429`, `0.158503`) root-cause bottlenecks while adding Group B `<tool_args>`-dense anti-memorization levers:

1. **Schedule & Boundary Reset Restoration (`wsd_decay: 0.22 -> 0.78`, `ink_ar_reset_boundary: 0 -> 1`)**:
   - In `nanotb/429`, `wsd_decay=0.22` kept `lr=0.01414` flat until `step=5715` (`prog=0.78`), causing `chord_swa` (`0.1561`) and `pema_chord` (`0.1471`) to lose to `raw` (`0.1450`), while `ar_reset_boundary=0` double-counted `block_residual` at boundaries `L0,3,6,9,12,15`. Restoring `wsd_decay=0.78` + `ar_reset_boundary=1` matches `nanotb/453` (`0.136158`).
2. **Ungated `UST-13` `extra/` Streaming (`extra_epoch_gate: 1 -> 0`, `extra_max_frac=0.38`, `0 -> 0.76` cooldown)**:
   - In `nanotb/429`, `extra_epoch_gate=1` (`ep_lo=0.85..1.65`) throttled `p_ex` to `0.11` (`139.5M` / `1,103M` ready `extra/` tokens = `7.2%`). Disabling the epoch gate streams `p_ex=0.38` from step 1 (`~480M` clean `UST-13` `extra/` tokens) before annealing to `0%` prior to `PEMA/SWA` (`0.78`).
3. **`1-win/sess + ArgDense(k=3)` Best-of-3 `<tool_args>`-Dense Golden-Ratio Window Selection**:
   - Measured on 240 real `/data/train` trajectories (`14.82M` tokens): switching `golden_part_tile=1 -> 0` with `argdense_k=3` cuts epoch length `377 -> 141` bins (`~2.3` diverse repo passes/hr vs `0.997`), raises unique repos per 64-bin window **`29 -> 67` (`+131%`)**, and boosts `<tool_args>` supervised density **`11.70% -> 15.07%` (`+28.8%`)**.
4. **Anti-Memorization Trunk + Post-Hoc OOS Calibration (`HydraLexicalMemory(8192, source0=True)` + `Canon-ACD` + `MLP-x0(init=0.08)` + `BurstClamp` + `hier_post_id_tau`)**:
   - Replaces `DenseVE` (`mem_gap=+0.0190` in `nanotb/429`) with `HydraLexicalMemory` (`source0=True` `{1,2,3,4}`-gram prime-hashed readout), post-norm depthwise `k=4` `Canon-ACD` (`3x` LR), `MLP-x0(init=0.08)` (`nanotb/438`), `BurstClamp` (`nanotb/439`), `DualSurface`, `SystemBodyMacro=8`, `SqrtRepo-ArgsLSE0`, and OOS-gated `hier_post_id_tau`.
5. **Hardened 8-Rank & `--mode final` Safety**:
   - Pre-`import torch` per-rank `TMPDIR`/`TRITON_CACHE_DIR`/`TORCHINDUCTOR_CACHE_DIR` (`Cause N4`), dataset-agnostic raw JSONL fallback when `tokens.bin` is absent (`--mode final`), N3-safe collective `try/except` fallbacks, and verified `nanotb.score --stateless` (`causal_check=True`, `roundtrip_check=True`, `stateless_check=True`, `budget.json={"test_time_adaptation": false}`).
