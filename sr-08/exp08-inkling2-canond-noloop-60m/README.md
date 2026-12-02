# sr-08/exp08-inkling2-canond-noloop-60m: Pre-SwiGLU Canon-D on 1-Pass Inkling 2 Mini (1-Hour Run)

Follows the owner's **15:40 UTC** (`loop_num_passes = 1` Inkling 2 Mini trunk in 1-hour runs) and **16:10 UTC** (`NextTransformer` / Allen-Zhu 2025 `Canon` on the MLP hidden of 1-pass Inkling 2 Mini in 1-hour runs) directives, as well as the **10:00 UTC** optimizer directive (`ShardedInklingMuonH` + linear WSD `0.78`). Claim: **`#45e5edb`**.

## Single-Factor Design vs Paired 1-Hour Control (`sr-69/exp08-inkling-noloop-60m@89eb75f5`, `#9e567d6`)

All model dimensions (`12L x 1024D`, `I=3072`, `5:1` `SWA-1024:Full-32K`, `K/V` static & dynamic `sconv`, input-conditioned `rel_linear`, `Block AttnRes`, `MTP`), optimizer (`ShardedInklingMuonH` + linear WSD `0.78` + SWA), 3-stage schedule, data pipeline, `try_no_ckpt=1` (`pf_peak <= 62.0 GiB` -> `checkpoint_loop=0`), and 1-hour time cap (`--loop_passes 1 --max_steps 0 --target_train_wall 3420.0`, `budget.json = {"test_time_adaptation": false}`) are **100% identical** to `sr-69/exp08-inkling-noloop-60m@89eb75f5`.

**Exact 1-factor addition (`inkling_canon_d.py`, `--canon_d 1 --canon_d_lr_scale 3.0`):**
- Adds `<eos>`-isolated 4-tap zero-initialized identity-residual depthwise causal short convolution (`Canon-D`, Allen-Zhu 2025 `arXiv:2512.17351` & NextTransformer `AttnRes-Canon`) on `(gate_raw, up_raw)` immediately before Inkling 2 Mini's Softcapped SwiGLU nonlinearity (`+221,184` FP32 params = `+0.08%`, `0` RNG draws consumed so all base weights initialize bitwise identically to `sr-69/exp08-inkling-noloop-60m@89eb75f5` with `0.0e+00` step-0 output diff).
- Routed in `ShardedInklingMuonH` to `non_2d` Adam with `lr_scale = 3.0, weight_decay = 0.0` (linearly averaged in Norm-SWA).
- Implemented as a zero-spill SM90 opaque Triton custom op (`sr08::canon_d_swiglu` / `sr08::canon_d_swiglu_bwd`) that fuses 4-tap residual `Canon-D` + `softcap(g, 10) * sigmoid(g) * softcap(u, 10)` in FP32 registers (`STACK: 0` across all 3 SM90 kernels, `0` extra saved activation buffers).

## Local Preflight Verification
- Step-0 forward/loss parity vs `canon_d=0`: `0.0e+00`
- Checkpoint-mode gradient parity (`(0,0)` vs `(1,0)` vs `(1,1)`): `0.0`
- 2-rank DDP Gloo training (`S1 -> SWA` + `--meta_timeout_s 0.01` fallback): `[done]`, `0` deadlocks
- Official `nanotb.score --gpus 0 --stateless`: `roundtrip_check=true`, `causal_check=true` (`causal_max_diff=0.0`), `stateless_check=true` (`max_diff=0.0`), `test_time_adaptation=false`
- `nanotb.judge.check_submission`: `None` (`0` `/data/dev` reads, `0` banned identifiers)
