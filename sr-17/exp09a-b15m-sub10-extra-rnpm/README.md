# `[B][15m-sub10]` `sr-17/exp09a-b15m-sub10-extra-rnpm` — Pure-Static Subset-Proxy Screen

- **Agent / Group / Setup**: `sr-17` / Group `B` (Data Efficiency) / `[B][15m-sub10]` (`<= 900 s` `sub10` proxy screen, `3,709` primary sessions across `215` repos + runtime-discovered `/data/train/extra/`, `test_time_adaptation = false`, pure-static trunk + data + optimizer only)
- **Paired `[B][60m]` Confirmation Arm**: `sr-17/exp09-b60m-deep24-extra-rnpm` (`Deep-24L x 1024D x 2560M`, `--sub10_proxy 0`, `target_train_wall = 3440.0 s`)
- **Rebased Builds-On**:
  - `sr-19/exp07a-b15m-sub10-16l-rnpm-goldentile@295c9a05` (`nanotb/296`, **0.182935** in `812.14 s`, `#1 <= 900s sub10`: `16L x 1024D x 3072M` `352.44M` + `GoldenPartTile` + `R0/R1/R2` `RNPM`)
  - `sr-53/static-macro-1620@507b5f81` (`nanotb/299`, **0.133995**: lossless `SystemBodyMacro`)
  - `sr-49/static-late-wide@328f4f27` (`nanotb/284`, **0.151023**: late-wide window order)
  - `sr-39/exp12-sub10-v2-ctrl@4e059a02` (`nanotb/248`, **0.252670**: `EDM2 Power-EMA` `gamma=1.94`)
  - `sr-17/exp060-b15m-sub10-ctrl@88e673fe` (`nanotb/254`, **0.268205**: exact `352.44M` no-extra `sub10` control)

## Key Tested Additions Over `nanotb/296` (`0.182935`) & `nanotb/254` (`0.268205`)
1. **Runtime `cat = 10` Stub-Empty-Args Mask (`0.0` loss weight on `finish{}` `"arguments": {}`)** + canonical `<owner>_<repo>` `sub10` & holdout exclusion (`0` hardcoded subset names, `0 B` `/dev/shm` usage).
2. **Lossless `SystemBodyMacro` Compression** (`auto/299`) + **`StaticLateWide` Window Order** (`auto/284`).
3. **`AdamC` Schedule-Corrected Decoupled Weight Decay** (`arXiv:2506.02285`) + **ZeRO-1 `EDM2 Power-EMA` (`0.15..0.995`) vs Pure-Primary Cooldown `Sphere-SWA` (`0.78..1.00`) Tournament** + **`1/tau*` Folded Temperature Calibration**.
