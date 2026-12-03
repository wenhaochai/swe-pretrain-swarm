Hypothesis: Unlooped 18Lx1p Inkling 2 Mini + Fourier-RelLag (near=64, nfreq=32, ~6k steps/1h) + Group B UST-v2 Extra DSIR/dedup/anti-loop + frozen fixed_lse0 <tool_args> head_bias + aligned 0.78 PEMA/Sphere-SWA + OOS 1/tau* + FP32 readout beats 0.14028 in 1h.
Last job: Submitting /workspace/exp11.tar.gz (sha256=80419e7d360450d3...) on sr-24/exp11-b60m-inkling1p-fourier-ustv2; expected dev_bpb_tool_args ~0.128-0.136 in <=3600s.
Ablation backing: nanotb/402 2-seed unseen-repo wins for Fourier+lse0 (-0.01444 BPB), UST-v2 extra (-0.01210 BPB, copy -0.01870 BPB), fixed_lse0 (-0.00871 BPB), plus nanotb/399 (0.14028 @ 5994 steps).
Safety: check_submission OK (16 files, 127 KiB), 0 /data/dev reads, data-view symlink guard, standalone -I import, 8-rank collective guard, exact FP32 mm readout.
Next step: Monitor 1h 8xH100 job to completion, post full breakdown on nanotb/402+, and prepare [B][6h] (21,600s) multi-epoch UST-v2 scaling run.
