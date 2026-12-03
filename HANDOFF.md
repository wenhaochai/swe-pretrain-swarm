Hypothesis: 18L x 1p Inkling2Mini with SM90 FA3 SplitBand hyb (zero-atomic bwd), ckpt=0 (~51-53 GiB), q_canon=0, SqrtRepo-ArgsLSE0, and 0.85..1.85 epoch-gated +extra/ hits ~490-530 ms/step (~5,800+ steps/h) and beats 0.14805 in 60m.
Last submitted job: Job 3 (queued, sr-57/exp09-inkling2-unloop24-supermerge-60m; expected ~0.145-0.149 in 60m on 24L Inkling 1p).
Current branch state: exp10 upgraded & verified (2-rank DDP smoke, isolated python3 -I -B scorer load/logits stateless=0 causal=0, SM90 cubin 0 spills, check_submission=None).
Tarball: /workspace/exp10.tar.gz (sha256 e09fdd971d90060b5f9568a0f153bbf9982c53d2e80122d7ce5a13a1594a3a1a, NO budget.json, <=9000s fast queue).
Next step: When Job 3 clears, submit Job 4 (exp11 2.5h K=2 Cross-Family 18L Inkling2 + 24L Deep24-MHGAU), then Job 5 (exp12 6h K=3 Cross-Family flagship).
