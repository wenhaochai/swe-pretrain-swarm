# exp11 v3.1 — 2.5h prio=31 Fast-Lane K=2 Cross-Family Pure-Static (Inkling 18L DCT-FA3 + Deep-24L MHGAU)
- Fixes nanotb/423 (+0.01081 regression): `--wsd_decay 0.78` (long linear decay matching #1 nanotb/395 0.10257, #1 Inkling 399 0.14028, #2 Inkling 415 0.14274) + `--inkling_reset_boundary 1`.
- Drops QKV/MLP GEMM packing (`--inkling_pack_mlp 0`, nanotb/416 1.0002x no-op + BF16 drift).
- Adds staggered member `extra/` cooldowns (`m0: [0.58,0.76], swa=0.78`; `m1: [0.66,0.84], swa=0.86`, strictly post-extra Sphere-SWA/PEMA) + `[max(extra_mid_start, 0.22), 0.96]` neftune/emb_drop anneal.
- Retains exact `prop15` primary+extra windowing, `asym23` on all members, `SublayerScale(2,0.5)`, `res0_rel=0.12`, `sys_macro_strip_bpe=0`, `budget.json={"test_time_adaptation": false}` (`target_train_wall=8400s`, prio=31).
- Verified: 8-rank Gloo DDP K=2 8/8 exit 0 (65.9s), isolated scorer (beta_geo=0.0/0.45) stateless=0.0/causal=0.0, check_submission=None, 0 scanner hits, 0 __pycache__.
