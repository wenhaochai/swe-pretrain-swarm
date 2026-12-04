Result: job 7 (nanotb/560) completed ok=True in 847.44s (1233 steps vs 1232 in nanotb/546, dev_bpb_tool_args=0.221591 vs 0.221347).
Tarball: /workspace/sr53-ink-v2-clear15.tar.gz SHA256 47fdecefc1c85ecca8c82b52588a9dfcc784546d16c2c37f795b33563b7eb93d.
CUDA events: S2 opt 18.81ms vs 19.39ms (-0.58ms), pure-GPU step_s 436.4ms vs 436.8ms (-0.4ms/step); sub-ms null effect since fwd_trunk+bwd=92.6% of step.
Checks: roundtrip=True, offsets=True, causal=True, stateless=True, dev_access=[], over_budget=False.
Next step: pivot to fwd_trunk+bwd kernels starting with job 8 (sr-53/ink-v2-lex15 smoke accepted 04:11:01Z) and fused dyn/static sconv + attn v3.
