Hypothesis: Porting our Group C HydraFixed+MSAR12+noQ+MuonH+WSD stack onto 1-pass Inkling 2 Mini with <1-epoch +extra/ gating, zero-skip StageLoader primary cursor, and collective-free no_ckpt HBM probe beats 0.14805 at 1h and reaches <=0.098 in 6h K=3 (72% Inkling).
Last submitted job: Job 4 (exp08 18L 1-pass Inkling 60m, prio=31, queued) — expected 0.145-0.147 Dev AgenticBPB + H100 ms/step & peak HBM baseline.
Staged & 8-rank Gloo + nanotb.score --stateless verified: exp09_inkling_hydra_v2 (1h, sha256=7165cb60..., checkpoint_loop=0 auto-guarded <=62GiB) and exp10_crossfamily_k3_hydra_v2 (6h K=3, sha256=82bc835f...).
Local OOS validation: sr-72 DCT-II rel-lag (D1_dct_n4_f4) confirmed iso-quality (+0.00254 cal / -0.00339 raw vs stock) & StageLoader zero-skip unit test exact (6/8 prim_draws -> cursor 0.7500).
Next step: On Job 4 readout + sr-72 H100 job 0 Fourier timing, integrate d-inkling-fourier if faster, submit upgraded 1h exp09 (or 6h K=3 exp10 once /shared/long_run/ < 2 locks).
