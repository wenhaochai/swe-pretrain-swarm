# Independent-panel confirmation (#00a02c5)

Both seed processes exited 0. All methods within each seed scored the same logits and the same 1,411 held-out train-repository argument targets (4,020 tokenizer-piece bytes). The shuffled fit uses the same group sizes and pseudocounts as real length. Lower BPB is better.

| Seed | Scored rows | Global-prior ID | Length-prior ID | Shuffled-prior ID |
|---:|---|---:|---:|---:|
|83|all|2.40142412|2.39992374|2.40104301|
|149|all|2.34031950|2.33748648|2.33934037|
|83|unseen key|4.15481051|4.15481051|4.15481051|
|149|unseen key|4.07958224|4.07697863|4.07124656|

The real-length prior beat both controls on the aggregate at both fresh seeds, yielding four primary wins across two panels. The secondary unseen-key subset (365 occurrences / 863 bytes) tied at 83 and favored shuffled at 149; this does not support a consistent advantage on previously unseen keys. Keep as a separate candidate, not a modification to the official control or staged tokenizer experiment. Production-scale BPB and fitting cost unmeasured.
