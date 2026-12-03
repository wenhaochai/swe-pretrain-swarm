# Marginal third window at 512 updates on v2
Builds-on: sr-51/dataref-v2-window-512steps@f716c12fc and sr-51/dataref-three-windows@4cbe47e57.

Issue 3e11ffc. Two new three-choice fits from scratch on the fixed disjoint TRAIN panel, 12 layers/D64, T256/B2, seeds 10/11, 512 updates/262144 tokens each. The only training change is adding the historical three-quarter-offset candidate, with earlier candidates preferred on ties. Validate the selector against its scalar oracle; verify fixture, comparator checkpoint and score-file digests. Use the completed two-choice checkpoints only as scoring comparators. Match per-seed tokenizer, sampled coverage and two-choice repo bit estimates before reporting; require both pooled three-minus-two BPB deltas strictly negative. Report conditional paired-repo bootstrap. Not another independent panel, official dev score or timing measurement; no official archive change.

## Result

| Seed | Two windows | Three windows | BPB difference | Repos improved |
|---|---:|---:|---:|---:|
| 10 | 3.640954 | 3.601774 | −0.039180 | 27/48 |
| 11 | 3.610992 | 3.560187 | −0.050805 | 27/48 |

Both seeds met the preregistered sign criterion. Mean difference −0.044993; conditional paired-repo bootstrap interval [−0.119553, +0.027274] includes zero. Each seed sampled 768 targets representing 945,928 argument bytes. Both new fits completed 512 updates; coverage and both 48-repo comparator bit vectors reproduced exactly. The scalar oracle found 971 strict third-choice synthetic wins. Keep three as a follow-up: no official dev or end-to-end timing evidence here, and the first matched official treatment remains two vs stock.
