# Does limiting repeated argument IDs improve the two-window selector?
Builds-on: sr-51/window-context512@15a3b0dcd

Preregistered TRAIN-only comparison. Rank the same two candidate windows by sum over eligible argument token IDs of min(count,4), rather than total count. Repeated punctuation or boilerplate need not indicate new examples; the cap may also undervalue genuinely useful repetition. Same exclusions, tie rule, candidate starts, one window per session, scoring protocol and T512/B1/256 updates. Two fresh args8 candidate fits, seeds 4 and 5. Baselines are the pinned prior raw-count selector checkpoints, used only in scoring, never to initialize training. No cap sweep. Retain for further study only if both pooled BPB deltas against raw count are strictly negative. Report repo wins and joint repo bootstrap; no claim about GPU cost. Commands: `python -IB capped.py prepare OUT T512_REF`, `work OUT 4`, `work OUT 5`, `report OUT`. Keep arrays, checkpoints and evaluation vectors out of git.

## Result: retain the raw-count selector

Raw → capped held-TRAIN argument BPB: seed 4, 3.637238 → 3.638099 (+0.000861; 20/48 repos improved); seed 5, 3.627104 → 3.627104 (zero pooled delta; 0/48 improved). Mean +0.000430, joint conditional 95% paired-repo interval [−0.008845,+0.009211]. Both fits completed 256 updates. Original workers timed out in scoring; the scoring-only rerun used the completed checkpoints and passed both reference checks. No evidence here that capping improves on raw count; this is not evidence about the GPU dev score or about how many training rows changed.
