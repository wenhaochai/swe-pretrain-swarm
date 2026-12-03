# Within-role shuffled weights versus their conditional mean (#1962ef7)

All arms trained for 108 updates and scored the same 1,411 argument targets / 4,020 bytes on held-out training repositories. Each seed's mean and shuffled arms used the same minibatches and shuffle stream; the mean arm replaced draws by their per-sequence, per-role average. Per-role total-weight assertions passed. Both seed processes completed, exit 0. Lower BPB is better.

| Seed | Ordinary | Conditional mean | Shuffled | Training occurrences differing from mean |
|---:|---:|---:|---:|---:|
|83|2.47514449|2.46504673|2.45870066|1,062|
|149|2.38232374|2.37409900|2.35037716|1,368|

Four strict paired wins. Shuffle minus mean was -0.00634607 and -0.02372184 BPB, beyond the gain from changing average role weights. This supports the tested shuffle on this short-window proxy, not arbitrary noise, and is not an official dev or GPU timing result. Next: audit actual within-role weight variation at production packing lengths and test a fixed second shuffle stream before considering an official arm. Do not change macro-only job 1.
