# Distribute capped MTP supervision across equally weighted positions

Builds-on: sr-51/role-prior-quality@df3b73b72 (the args8 controls only). Related: sr-52/inkling2-mtp-cap-audit found CPU top-k tie locations differ from a uniform reference, not a demonstrated loss or GPU effect. Test the location choice directly, changing neither category quotas nor total auxiliary weight. At each horizon (2,3), stable-sort positions into tiers 1, 0.5, 0. For a tier of n candidates with quota k, choose source-order indices floor((j+1/2)n/k), j=0..k-1. All positive-validity gates, category masses, MTP schedule/coefficient, trainer and score head stay stock. Each optimization call compares its selected weights to stock topk and logs newly selected positive positions. Selection can also change summation order. This readable CPU implementation is not proposed as a fast GPU kernel.

Two fresh actual-trainer fits, seeds 2/3, 128 steps, T256 V512 D48 six layers. Compare to pinned, from-scratch args8 controls on identical TRAIN fixture and panel. Controls are used only for evaluation; they never initialize treatment. No role-prior bridge; 'bridge' directory/column is the inherited treatment slot. Sample 32 argument targets per held TRAIN repo on each seed, score unchanged static model on the original 48 repo panel and check reproduced control bits. Primary gate: both pooled BPB deltas negative **and** positive-weight selections change for both seeds. Otherwise shelve (if no exposure, report uninformative). Report changed/positive target selections per horizon, all BPBs and repo wins, and paired repository interval. Positive screen warrants independent replication; no H100 claim or official dispatch. Test before GPU implementation because sorting cost can erase quality gains at fixed time.

`python -IB ties.py`; `python -IB study.py prepare OUT PRIOR_QUALITY_ROOT`; `train OUT SEED` then `pair OUT SEED` per seed; `report OUT`.

## Result: retain stock top-k

| Seed | Control BPB | Stratified BPB | Difference | Repos improved | Newly selected / positive (h2; h3) |
|---|---:|---:|---:|---:|---|
| 2 | 4.110149 | 4.133351 | +0.023202 | 21/48 | 959/2400; 954/2392 |
| 3 | 4.176008 | 4.146741 | −0.029267 | 32/48 | 681/1490; 678/1489 |

The treatment changed positive-weight positions at both horizons and seeds, while the selected weight multiset matched stock in each checked optimization call. Pooled held-TRAIN argument BPB improved at only one seed. Mean difference −0.003033 BPB; descriptive paired-repository 95% interval [−0.029048,+0.025685], conditional on these seeds and panel. Both control score vectors reproduced. Failed the preregistered two-seed quality criterion: no port to GPU, no retuning here.
