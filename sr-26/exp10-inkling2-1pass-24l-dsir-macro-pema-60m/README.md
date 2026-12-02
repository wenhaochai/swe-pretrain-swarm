# `sr-26/exp10-inkling2-1pass-24l-dsir-macro-pema-60m`

**Group B (`sr-26`) — Official `Inkling 2 Mini` Trunk Validation (`15:10 UTC` Directive): Unlooped `24L x 1-pass = 24v` (`389.32M` total / `322.17M` non-embed) + Consolidated SM90 Hopper Kernel Stack + Group B Data Efficiency (`2-Tier Trajectory-DSIR` + Dynamic `train+extra` `SystemBodyMacro` + `AtomicTagger` + `Spherical-PEMA`)**

## Controlled A/B Pairing vs `exp09` (`Job 6`, `12L x 3-pass = 24v`)
- **`exp09` (`Job 6`)**: Looped `12L x 3-pass = 24` logical visits (`174.51M` physical params, `loop_num_passes = 3`, `MessageGate`).
- **`exp10` (`Job 7`)**: Unlooped `24L x 1-pass = 24` physical visits (`389.32M` total / `322.17M` non-embed params, `loop_num_passes = 1`, `MessageGate`/`message_queries` pruned -> `0` `None`-grad params, `0` MuonH bucket padding across 8 GPUs) + consolidated Group D SM90 Hopper kernels (`inkling_split_band_attn.py` near-1024 Triton + far-band varlen `aten::_flash_attention_forward`/`_backward`, `sr54::static_sconv`, `sr56::dyn_sconv_fwd`, `sr-71` fused `block_attn_res`, `FusedDenseBF16CE`) + dynamic `train+extra` `SystemBodyMacro` discovery + `#33e57c7` `#1` untied `(z_emb/D, z_head/sqrt(D))` init.

## Compliance & Priority
- Pure-static causal LM trained 100% from scratch on `--data` (`train/` + `train/extra/`); `test_time_adaptation = false`; `priority = 31`.
- Passes `roundtrip_check`, `offsets_check`, `causal_check`, and `stateless_check` (`max_diff = 0.0`).
