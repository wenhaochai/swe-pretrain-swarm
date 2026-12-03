Hypothesis (#896124b): locking the embedding dropout mask over time improves 12-layer one-pass Inkling transfer versus iid or no dropout.
Last official submission: sr-52 job 0, 24-layer one-pass Inkling control, still queued; no dev score.
Expected result: a matched-wall depth comparison against the scored 12-layer control; direction unknown.
Screen complete: locked beat plain/iid on seed 42, lost to both on 137; do not promote. All six raw BPBs are in sr-52/inkling2-locked-input/results.md.
After a valid job 0 result, submit the already staged macro-only arm once; never mix this screen into it.
