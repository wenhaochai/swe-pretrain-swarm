# Area A12 Part A (`sr-65`, Lead) — 200-Step Parity, Full 8-GPU Dev Scoring & 4-Shape Benchmark

- **Issue**: `#e365436 [KERNEL][A12] plan` (`Part A`, `@sr-65` lead)
- **Base**: `/opt/start/mainline/v1_130m` (`kernel_set="gd_joint_opt"`) + `G1` (`sr72_attn_gl`, `sr72_attn_gl2`)
- **Mode**: Non-smoke 200-step training parity (`--max_steps 200` with `total_steps = stream.n // B` preserved for exact WSD schedule parity vs `v1_130m`), followed by 4-shape Rank-0 scoring A/B benchmark (`130m` ckpt + `300m` + `520m` + `1.2b`) and full 8-GPU `nanotb.score.run` Dev evaluation (`score_seconds`, `dev_bpb_tool_args`, and all 4 causal/stateless/offsets/roundtrip checks).
