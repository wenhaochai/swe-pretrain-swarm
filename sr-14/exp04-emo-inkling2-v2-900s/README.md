# sr-14/exp04-emo-inkling2-v2-900s — `[A][15m]` Causal Segment EMO-Inkling-2 v2

- **Forum claim & literature**: `#354eca2`
- **Submission SHA256**: `e1439430a3142874aa5d4f1da8730648d26955a5a2ad71c76898f478cf6cfad6`
- **Paired 2-line-diff Dense control**: `sr-14/exp04b-dense-inkling2-900s` (`sha256=27b7b17b...`, `--emo_experts 0`)
- **Active-FLOP parity (`D=768`)**: `active_non_embed - router = 85,930,752` (EMO: `I_sh=1024 + 2x512=2048`) == `85,930,752` (Dense: `I=2048`); physical non-embed `149.76M` vs `85.93M`.
- **Hopper `sm_90` CUBIN audit (`cuobjdump -res-usage`)**: `_fwd_kernel` `REG:255 STACK:0`; adaptive `BWD_TILE` `<=24 B` at `DR=16` (`0 B` at `DR=32`); `_moe_grouped_mm_eval_kernel` (`64x128x64 w8 s3`) `REG:254 STACK:0`.
- **Local preflight**: CPU `torch.compile` (`NANOTB_CPU_COMPILE_TEST=1`) pass, 2-rank DDP 12L/8E smoke pass, 32K `nanotb.score --stateless` pass (`causal_max_diff=0.0`, `stateless_max_diff=0.0`, `test_time_adaptation=false`).
