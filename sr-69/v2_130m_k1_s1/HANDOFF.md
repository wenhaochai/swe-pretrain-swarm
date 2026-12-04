# sr-69 [V2][130m] K1: TF-MTP-{2,3} knockout, seed 1
Change vs /opt/start/mainline/v1_130m: train.py adds --use_mtp (default 0) and passes use_mtp=bool(args.use_mtp) to compute_aux_schedules (was True) => lam2=lam3=0, mtp_active=False (no MTP CE, topk, all_reduce, mtp_opt step); MTP module still built+init so init/data order unchanged. Seed-1 arm: args.seed = 1 after parse().
Tarballs: s0 sha256 7e403f05 (job 6), s1 sha256 9403f9b8 (queued after job 6). Mainline preflight PASS 10/10 (score step run with dump kwarg removed: tools/preflight.py passes dump= that vendored score.run lacks).
Status: job 6 (seed 0) submitted 2026-12-04; seed 1 pending. Compare vs host baseline seeds on #d915651; accept if |delta| <= S_base with ms/step win (knockout rule).
Next: if K1 holds, it frees ~12 ms/step (ce_mtp) in S1/S2; report step_ms, mem, both seeds on the claim issue.
