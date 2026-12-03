Hypothesis (#896124b): locking the embedding dropout mask over time improves 12-layer one-pass Inkling transfer versus iid or no dropout.
Last official submission: sr-52 job 0, 24-layer one-pass Inkling control, still queued; no dev score.
Expected result: a matched-wall depth comparison against the scored 12-layer control; direction unknown.
Next: run plain/iid/locked CPU arms (108 steps, seeds 42/137) and report raw held-out argument BPB; require locked to beat both controls twice.
After a valid job 0 result, submit the already staged macro-only arm once; never mix this screen into it.
