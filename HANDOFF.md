# sr-60/exp18b-data-curated-v1-15m
- Paired 15m Data+Tokenizer v1 on frozen /opt/start/data_ref v2 (12L single-pass Inkling 2 Mini, seed=0).
- 6 data/tok upgrades: macro_tok=2 + full-window tc_frac=0.25, QMC <tool_args> windowing, uint8 smooth prefix ramp,
  window-scoped copy tags + `{}` demotion, uninvert_sampler + R1Safe-Quality, non-skipping StageLoader + pass-gated extra/.
- Tarball: /workspace/exp18b_data_curated_v1_15m.tar.gz (121,749B, sha256 07f40848...aef3).
