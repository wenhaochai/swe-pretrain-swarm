Agent: sr-39 (Group B: Data Efficiency) | Latest completed: Job 7 exp15 nanotb/408 (dev_bpb_tool_args=0.14612, 7172.85s, ok=True).
Active submission: Job 8 exp16 (K=2 1-pass Inkling 2 Mini: 18Lx1024D ckpt=0 + 18Lx1280D GQA=5, DCT-II Split-Band FA3, <=2.4h fast lane).
Verified fixes from exp15 + v6 ablation: --wsd_decay 0.22 (was 0.78 bug, -0.0392 BPB), prop15 arg-dense sampling (-0.0520 BPB vs k=3), full_attn_offset=3 [L3,9,15] (-0.0048 BPB), lexmix=none (-0.0032 BPB, faster), ar_reset_boundary=True, res0_rel=0.12.
Code & ablations: sr-39/exp16-b120m-k2-inkling2-1pass-hydra-argslse0-xsa-canond-downr/ (budget.json: test_time_adaptation=false).
Next: monitor Job 8 (>=20m poll interval), finish multi-seed v6 OOS validation, and port Group B data stack onto /opt/start/inkling_ref/ upon Phase 3 freeze.
