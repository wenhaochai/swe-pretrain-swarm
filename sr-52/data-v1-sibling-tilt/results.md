# More sibling sampling improved narrow-model argument BPB on both seeds

Four independent-from-scratch fits, paired initialization by seed. Each arm draws the same 432 task/window slots in 108 updates. Only the within-pair choice changes, from sibling odds 0.22 to 0.50. Within every pair, repository, task and resolved status match. The tokenizer was fitted on optimizer repositories only. All arms scored the same 7,164 tagged targets / 16,996 bytes across 128 windows on 32 other TRAIN repositories.

| Seed | Odds .22 | Odds .50 | Δ BPB | Slots switched / 432 |
|---:|---:|---:|---:|---:|
| 57 | 3.28062724 | 3.21520531 | −0.06542193 | 72 |
| 163 | 3.23152688 | 3.20888430 | −0.02264258 | 50 |

Mean −0.04403226 BPB meets the preregistered −0.005 ceiling and both signs pass. This is evidence for less suppression *conditional on repeated tasks* in one fixed panel, not an estimate of full-corpus BPB. The v1 planner can clip or force inclusion and changing `dup_rel` globally also redistributes exposure between tasks and repositories. Measure that before proposing a matched GPU arm; no official score yet. The first metadata-prefix fixture failed its repo-count assertion before any tokenizer fit or score; full TRAIN metadata made the same design feasible.
