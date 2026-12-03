# sr-15/exp11-a60m-inkling2-16l-fa3carrier-subscale-softcap-propwin

Group A 1-hour (`<= 3,600 s`, `test_time_adaptation = false`) pure-static `1-pass` `16L x 1024D x 3072` (`H=16, KV=8, head_dim=64`, `0.0%` 8-GPU MuonH padding, `ckpt=0`, `stage3_double_batch=0`) Inkling 2 Mini.

- **Submission SHA256**: `e9c8616152b5dc87d3bac8d3196eb1efee68edb5f7f7244a02a75584f0db3e15` (`job=1`)
- **Builds-on**: `sr-15/exp10-a60m-inkling2-wide16-msar12-canond-argslse0@52a4793b`, `sr-01/exp09-inkling2-unloop24-fa3-carrier-60m@6de28ddb`, `sr-03/exp08-a60m-inkling2-18l-dct-subscale-smear-hydra@7a152b26`, `sr-32/exp08a-b60m-ink16-dsir-sysmacro@e24b083e`
- **Key changes over `exp10` (`nanotb/440`, `0.15041` in `3,524.1 s`, `3,124` steps)**:
  1. **Native SM90 `FA3-Carrier` + `16L x 1024D` (`2:1` GQA, `stage3_double_batch=0`)**: replaces `918 ms/st` S2 / `1,772 ms/st` S3 materialized exact-tap `rel_bias` on `D=1280` with SM90 `FA3SinkAttn` (`Carrier-RoPE` SWA-1024 + `NoPE/AtomBridge` Full-32K + `x0_ve` + exact `(out_tot, lse_tot)` sink backward) while keeping `0.0%` 8-GPU MuonH bucket padding across all 6 2D parameter shapes (`16, 8, 32, 48, 16, 32`).
  2. **4-seed CRN `R5+R6` Trunk & Readout Stack**: `SublayerScale(2.0, 0.5)` (`-0.0146`), fused SM90 `asym_prebias` sigmoid softcap `23*sigmoid((u+5)/7.5) - sc0` on `u = z + head_bias` (`-0.0174`), `Hydra-Src0` (`-0.0162`), `x0_ve` (`-0.0135`), `AtomBridge` (`-0.0129`), `ar_reset_boundary=True`, `MSAR-12`, `Canon-D@3.0x`, `ArgsOnly-LSE0(mpt=8.0)`.
  3. **Data & Schedule**: `<tool_args>`-proportional `prop_exact(alpha=0.15)` multi-window sampling (`-0.0654` CRN), `--wsd_decay 0.78`, `0.85`-primary-epoch-gated `42%` `/data/train/extra/` annealed `[0.58, 0.76] -> 0`, `system_bodies` macros, post-extra `PEMA(1.0 / 0.75)` + `Sphere-SWA` tournament, and OOS `inv_tau` calibration.
