Hypothesis: [B][2.4h] Unlooped 18Lx1024D (H16/KV4x64, ckpt=0, pack_proj=0, indep_head=0) Inkling-2-Mini + DCT-FA3(64,32) + BoundFull[3,9,15] + SublayerScale(2,0.5) + FullHistory-AR + wsd_decay=0.22 + Group B Data Engine v3 (PropExact + UST-13 + post_logit id_inv_tau).
Last submitted job: job 0 queued — sr-18/exp07-b60m-inkling2-unloop18-dualsurf-ve-hyb@f29f2c26a (expected ~0.142-0.146 Dev AgenticBPB in <=3550s).
Next step: Run 2-seed (101, 202) repo-disjoint <tool_args> BPB CPU ablation on exp08 (A0..A6), lock empirically winning flags, pass all 4 pre-submit gates, and submit [B][2.4h] exp08.
Active blockers/risks: Added M.uncompiled_blocks() inference/calibration guard (0 Inductor recompiles), set H16/KV4x64 (hd_qk=128 native FA3), indep_head=0, pack_proj=0, and clock-free wall controller.
Branch root: Pure-static speedrun submission files + HANDOFF.md (test_time_adaptation=false, <=9000s fast lane).
