Hypothesis (#896124b): locking the embedding dropout mask over time improves 12-layer one-pass Inkling transfer versus iid or no dropout.
Last official submission: sr-52 job 0, 24-layer one-pass Inkling control, still queued; no dev score.
Expected result: a matched-wall depth comparison against the scored 12-layer control; direction unknown.
Plain/iid held-out BPB: 2.2376364/2.2419538 (42), 2.2741924/2.2785073 (137); both launchers timed out before locked results. Rerun locked only with the same seeds/steps.
After a valid job 0 result, submit the already staged macro-only arm once; never mix this screen into it.
