Hypothesis: Faithful #1(nanotb/381)+#2(nanotb/386) 18Lx1p Inkling2Mini super-merge (ckpt=none + SPLIT_FAR + BoundFull L3/9/15 + BoundaryLexMixV + SublayerScale(2,0.5) + DualSurface + TF-MTP + SqrtRepoBal ArgsOnly-LSE0(mpt=8) + pass-gated UST-13 [0.25..0.76]->0%) breaks <0.144 Dev AgenticBPB in 1h.
Last submitted job: job 0 (sr-21/exp06-b60m-inkling1p-18l-logodds-antiloop-thinkwrap@81e80b9a, queued; pre-UST13/ArgsLogOdds baseline expected ~0.24 due to logodds+thinkwrap traps fixed in exp07).
Current WIP: sr-21/exp07-b60m-inkling1p-supermerge-ust13 implemented & UST-13 verified (13/13 genuine <think> subsets).
Next step: Run paired 2-seed unseen-repo /data/train ablation (ArgsOnly-LSE0 fixed vs learn vs logodds, BoundFull+LexMixV, DualSurface+MTP) + 8-rank Gloo/opcheck/stateless/judge preflight.
Queue plan: Submit exp07 as job 1 the instant job 0 finishes (~3,525s total wall target).
