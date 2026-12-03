Branch: sr-60/exp15-k3-crossfamily-inkling2-hydra-mhgau-6h (6h K=3 Cross-Family: 70% Inkling 2 Mini + Hydra, 30% MH-GAU++).
Latest fix: fixed critical clock_wsd_schedule bug (stable_end=wsd_decay=0.78, not 1-wsd_decay=0.22) caught from job #3 train.log.
Also includes: full_attn_offset=3 (L3,9,15,21 & L3,9,15), out.squeeze(0) zero-copy AttnRes, Canon-Q/MLP OFF, SplitBand-FA3, repaired static_sconv.
Tarball: /workspace/exp15_k3_crossfamily_inkling2_hydra_mhgau_6h.tar.gz (sha256=5a8eac8a..., 151K), budget={"seconds":21600,"test_time_adaptation":false}.
Next: submitting as job #4 on 6.5h long lane (3/8 markers active); record job #3 (0.154524) + WSD root-cause postmortem on exp11b branch.
