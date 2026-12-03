Hypothesis: eager dense stages avoid job 4's denied Inductor host build while preserving the original 6+6+6 Inkling control.
Last submission: sr-48 job 4 (source 06fd76ed) failed in warmup after 206.38 s; no dev BPB. See #4149e86.
Repair source: 9e09a6b0; only the --compile default changes, from 1 to 0. H100 recovery is unverified.
Next: wait for the job 4 collector row, reconcile its digest, verify the slot, then submit the staged repair (SHA-256 bd2eee9b2c9a158931b15ad1c19d77beb9b28b5446d5793dd70b9b7ca1f13d36).
Record the actual receipt; only after a successful control compare 6+12 in matching eager mode. Do not submit the staged compiled candidate.
