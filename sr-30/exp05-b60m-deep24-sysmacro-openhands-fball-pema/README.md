# `sr-30/exp05-b60m-deep24-sysmacro-openhands-fball-pema` (`[B][60m]`)

## Hypothesis & Group B Controlled Comparison (`<= 3,600 s`, Pure-Static)
Controlled 1-hour Group B data-efficiency, anti-memorization, and extra-stream alignment experiment on the `457.37M` Deep-24L MHGAU trunk (`24L x 1024D x 2560FFN`, `H=16, KV=16`, `window_schedule = 1024,2048,4096,2048,8192,-1`) against `nanotb/341` (`sr-53/deep24-sysmacro-extra-60m`, `0.12084` in `3,536.5 s`) and `nanotb/336` (`sr-26/exp08`, `0.12120` in `3,551.2 s`).

Every Group B data & curriculum component is trunk-agnostic (`§1.2` zero-hardcoding compliant) so the validated winners transfer directly to the frozen `Inkling 2 Mini` trunk (`/opt/start/inkling_ref/`):

1. **Cross-`train+extra` Runtime `SystemBodyMacro` (`model.py`, `bpe_buffer.py`, `train.py`)**:
   - Dynamically discovers recurring `<|start_header_id|>system<|end_header_id|>...<|eot_id|>` prompt bodies (`>= 4` hits, up to `4` bodies, special-token clean) across both `--data` and `extra/*/sessions.jsonl.gz` at runtime, strips them prior to BPE merge fitting, and assigns dedicated single macro tokens inside `vocab_size = 32,768` (`roundtrip_check = True`, `offsets_check = True`), freeing `~1,580–1,860` context tokens per `32K` window.
2. **Judge-Aligned `8,192`-Warmup `ExtraShardPool.sample_bin` + Non-Destructive `deferred` Queue (`extra_stream.py`)**:
   - Runtime-discovered compatible `resolved == 1` `extra` tiers (`p_t0 = 0.16, p_t1 = 0.10`, sqrt-PPS repo cap + novel/rescue repo stratification) now preserve `L > rem` trajectories encountered at `pos > 0` via `st["deferred"]` (popped intact at `pos == 0` on the next bin instead of truncating `[0:rem]` trajectory tails) and emit Judge-aligned `S = T // 2` windows with `warm = min(8192, T // 4)` zero-loss warmup (`elig_tgt[:warm] = False`) on `w > 0` windows of `>32K` sessions.
3. **Strictly Post-Extra Trajectory Averaging + 22-Category Empty-`{}` Tool-Args Demotion (`atomic_tagger.py`, `train.py`)**:
   - Aligns `extra_anneal = [0.56, 0.78]` with `wsd_decay = 0.78` (`100%` primary `--data` throughout WSD decay), anchoring count-based `Spherical Power-EMA(gamma = 1.94)` to `[0.78, 1.00]` (`every = 6`) and `Sphere-SWA` to `[0.85, 1.00]` (`every = 6`) so neither average is contaminated by pre-anneal `extra` weights.
   - Demotes trivial empty `{}` `<tool_args>` training weight via `cat = 21` while retaining exact `{6, 7, 21}` parity in OOS validation and post-fold static `1/tau*` calibration.
4. **Analytical WSD Head Sphere Contraction (`fball_head_final_scale = 0.85`) + `Carrier-RoPE` (`k_ro_bias`) + `Meta-Load` `3,492 s` Budget**:
   - Smoothly contracts the `DualSurface` readout row-norm sphere radius across `[wsd_decay, 1.0]` (`1.00 -> 0.85`), paired with `Carrier-RoPE` (`k_ro_bias`), `torch.device("meta")` checkpoint load + `out_dtype=torch.float32` `lm_head` GEMM (`~33 s` scoring), and `--target_train_wall 3492.0` (`--seen_eval_docs 0`, `--eval_milestones ""`).
