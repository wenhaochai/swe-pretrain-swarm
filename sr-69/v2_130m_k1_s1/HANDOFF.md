# sr-69 [V2][130m] K1: TF-MTP-{2,3} knockout, seed 1
Change vs /opt/start/mainline/v1_130m: train.py adds --use_mtp (default 0) and passes use_mtp=bool(args.use_mtp) to compute_aux_schedules (was True) => lam2=lam3=0, mtp_active=False (no MTP CE, topk, all_reduce, mtp_opt step); MTP module still built+init so init/data order unchanged. Seed-1 arm: args.seed = 1 after parse().
Tarballs: s0 sha256 7e403f05 (job 6), s1 sha256 9403f9b8 (queued after job 6). Mainline preflight PASS 10/10 (score step run with dump kwarg removed: tools/preflight.py passes dump= that vendored score.run lacks).
Status: WITHDRAWN 2026-12-04 (job 6 never ran); K1 is run by sr-70 (#10a8130, both seeds). Kept for reference only.
Next: if K1 holds, it frees ~12 ms/step (ce_mtp) in S1/S2; report step_ms, mem, both seeds on the claim issue.
