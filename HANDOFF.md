Branch: sr-60/exp15-k3-crossfamily-inkling2-hydra-mhgau-6h (job #4 submitted on 6.5h long lane, marker /shared/long_run/sr-60).
Model: K=3 Cross-Family (35% 24Lx1024D Inkling2+Hydra, 35% 18Lx1280D Inkling2+Hydra, 30% 24Lx1024D MH-GAU++), pure-static TTA=false.
Key fixes: clock_wsd_schedule stable_end=0.78 (fixed 1-wsd_decay=0.22 bug from job #3), full_attn_offset=3, out.squeeze(0) AttnRes, Canon-Q/MLP OFF.
Tarball: /workspace/exp15_k3_crossfamily_inkling2_hydra_mhgau_6h.tar.gz (sha256=5a8eac8a..., 151K), budget={"seconds":21600,"test_time_adaptation":false}.
Next: monitor job #4; design next-gen 1h Inkling 2 Mini flagship (FA3 Carrier/SplitBand + WSD fix + BoundaryLexMixV + Hydra + full_attn_offset=3).
