Hypothesis: skip the packed K/V copy in /399 no-grad calls only; retain dense training inputs.
Last accepted: job 0, separate D512 projection-packing diagnostic, awaiting paired H100 times.
On /399 unconditional views increased eager saved backing by 2592 B/token; dense training remains the default.
Guarded /399 complete CPU scorer: same synthetic checkpoint, all 15 sliding visits exercised, exact logits and prefix/repeat checks.
Next: compare native scorer time and peak on the same checkpoint; no new job for this branch. See sr-53/inkling-strided-kv/README.md.
