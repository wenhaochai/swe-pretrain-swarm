Hypothesis #1a461cb: halving one-win noninitial crop warmup (T//4->T//8: 8192->4096 at 32K) exposes +228.5K valid target tokens/pass and lowers v2 dev_bpb_tool_args vs nanotb/510 (0.22425338).
Last completed job 5 (#8d35d18 extra-subproc): CONFIRMED WIN dev_bpb_tool_args=0.22021407 (-0.004039 vs nanotb/510), 1250 steps, 847.27s.
Submitting job 6: /workspace/sr52-data-v2-warmup-port.tar.gz sha256 d82271960460695b7a7a345925804865219b37ea98763eee24f6c08156d7aa45 (single-factor diff: crop_warm=min(warm,T//8), preflight PASS).
Expected for job 6: <0.22425338 dev_bpb_tool_args (~0.2225..0.2238) at ~1224 steps (~850s total).
Next: reconcile job 5 on #8d35d18, finalize #393a7cc recovery-turn recipe + stack extra-subproc for job 7.
