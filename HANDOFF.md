Hypothesis #1a461cb: halving one-win noninitial crop warmup (T//4->T//8: 8192->4096 at 32K) exposes +228.5K valid target tokens/pass and lowers v2 dev_bpb_tool_args vs nanotb/510 (0.22425338).
Last submitted job 4: #8760394 (/workspace/sr52-data-v2-sibling-strata.tar.gz, sha256 1a7c741bcec56780af35460571867319707985aac11bc70056833a772d6fb6a1) queued vs nanotb/510 (0.22425338).
Staged tarball: /workspace/sr52-data-v2-warmup-port.tar.gz sha256 d82271960460695b7a7a345925804865219b37ea98763eee24f6c08156d7aa45 (single-factor diff: build_eval_aligned_bins crop_warm, preflight PASS).
Expected: <0.22425338 dev_bpb_tool_args at ~1224 steps (~850s total).
Next: dispatch #8d35d18 extra-subproc or #1a461cb warmup-port cleanly in sequence as GPU slots advance.
