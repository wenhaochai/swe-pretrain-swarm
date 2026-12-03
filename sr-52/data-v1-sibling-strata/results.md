# Outcome-stratified sibling tilt passed the sampling audit

The candidate fits an inclusion-probability scale separately for every observed outcome label, matching that group's stock expected effective-token total after clipping. Only the selection plan in `train.py` differs from job 2. No held-out session was sampled. Synthetic missing-instance, missing-outcome, saturated and interior cases passed; the original .75 synthetic test mistakenly expected a nonidentity result despite saturated or homogeneous labels. The .30 interior test exercises actual reallocation; no production code or preregistered thresholds changed after that fixture failure.

| Seed | Full sibling Δ | 512-step sibling Δ | Full resolved Δ | 512-step resolved Δ | Full effective tokens Δ |
|---:|---:|---:|---:|---:|---:|
| 0 | +4.60 pp | +4.68 pp | +0.071 pp | +0.483 pp | −0.055% |
| 57 | +4.56 pp | +4.57 pp | +0.074 pp | −0.381 pp | −0.111% |
| 149 | +4.68 pp | +4.81 pp | +0.016 pp | +0.105 pp | +0.040% |

Maximum relative nominal outcome-group mass error <6e-10. The stock and candidate use the same sampler seed, holdout and hash/shard proxies per comparison; seed 149 is new, not independent training data. Repo distributions still differ (total variation 0.026–0.027). Source-token lengths, single 32K stage and no extra stream are research approximations. These measurements are neither a GPU preflight nor official BPB. Next official question: does this data-only selection change beat the matched 900s v1 control on judged argument BPB?
