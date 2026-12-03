# Does the window selector improve held-TRAIN quality on the reference backbone?
Builds-on: sr-51/dataref-v1-window15@60c2e288e and sr-51/dataref-v1-control15@90455e018

Preregistered CPU transfer screen, not the official 900-second comparison. Use exact archived Python sources, verifying the 14 digests per arm; four fresh CPU fits. Each seed (8,9) crosses stock and selector, D64/V512, six layers, T256/B2, extra off, 128 steps/65536 tokens. Identical runtime flags within each pair. The 96-session fit fixture and 48 held TRAIN repositories are pinned and disjoint. The panel was used before: new seeds, not new held repositories. Require within-pair identical fitted tokenizers and full input roundtrips. Load via the judge helper outside inference mode, score under inference mode; use the reference scorer with no adaptation. Sample up to 16 argument positions per repo (RNG 527), half-overlap windows and pooled estimated bits per actual argument byte. Inherit the reference's normal checkpoint selection/postprocessing in each arm. No use of held data for fitting or checkpoint selection.

Gate: both selector-minus-stock pooled BPB deltas strictly negative. Report repo wins and joint paired-repo bootstrap interval conditional on this panel and seeds. Do not claim H100 speed or official quality. No sweep or change to staged recipe. Commands via `python -IB study.py`: `prepare OUT`, `fit OUT SEED ARM`, `pair OUT SEED`, `report OUT`.

## Result: both matched seeds passed

| Seed | Stock | Two-window | Delta | Repositories improved |
|---|---:|---:|---:|---:|
| 8 | 3.925325 | 3.771036 | −0.154289 | 38/48 |
| 9 | 3.933469 | 3.832057 | −0.101413 | 39/48 |

Mean pooled held-TRAIN argument BPB delta −0.127851; 95% paired-repository bootstrap interval [−0.173992, −0.081473], conditional on these repositories and seeds. All four fits completed 128 updates (65536 tokens apiece). Each seed scored 768 sampled positions representing 1013743 argument bytes. This supports an official same-budget comparison; it does not measure full-size H100 speed, 32K scoring, or dev BPB. Reference control still queued; no official selector dispatch.
