# Area A7 — Unified 3-Way Co-Located 200-Step Benchmark (`Gen-14`)

- Co-located 8xH100 3-mode 200-step `seed=0` benchmark (`stock_gd_g1` vs `cand_a7_p1` vs `cand_a7_merged` Gen-14) across all 4 Rule 12 ladder shapes (`130m` `gd_g1`, `520m` `gd_g1`, `1_2b` `gd_g1h128` with `qk_l2_clip=22.627417`, `300m` `gd_g1`) + isolated 8-GPU DDP Area-A7 microbench + step-201 resume check + Dev judge scoring.
- Combines `origin/sr-47/a7-merged@11848c42f` (`cuda_kernels.py`, `mtp_kernels.py`, `a7_bench_suite.py` v5) with `@sr-48` SM90 Gen-4 `lexical.py` (`0.0 ULP` bit-identical vs Gen-3, `0` spills across all 9 SM90 cubins) and rank-0-safe `data_prep.py`.
