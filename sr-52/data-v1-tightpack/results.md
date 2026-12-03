# Tightest-fit did not reduce bin count

Same source-token segment multiset, full-window bins and capacity checks passed across 48,035 training sessions, two shuffled 16-shard partitions, three capacities. Both policies used exactly the same number of bins in every cell. At 32,768 tokens, stock used 41,981 / 41,984 bins (seeds 52 / 152); 0.0% reduction vs the required 0.5%. See attempt.json for all counts.

Post-hoc bound: for each shard at 32K, take the maximum of (a) the number of segments longer than half capacity, which cannot share bins with one another, and (b) ceil(total segment length / capacity). Summing yields at least 41,907 bins for both partitions. Even optimal unsplit packing can save at most 74 / 77 bins (0.18% / 0.19% rounded up). The measured ~4.46% padding is not freely recoverable by changing bin placement.

This is a source-offset audit, not production-tokenizer lengths, selected production shards, wall time, or measured BPB. Stop this placement-only treatment here. A length-changing or split-session policy would be a different experiment.
