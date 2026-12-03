# Second shuffle stream and packing exposure (#f715cce)

At 108 updates each, the ordinary and conditional-mean controls reproduced their previous BPBs to the displayed precision. Only the weight permutation stream changed from 5271 to 5297. All arms scored the same 1,411 targets / 4,020 bytes on the independent held-out TRAIN repository panel; lower is better.

| Model seed | Ordinary | Conditional mean | Shuffle 5271 (prior) | Shuffle 5297 |
|---:|---:|---:|---:|---:|
|83|2.47514449|2.46504673|2.45870066|2.46427330|
|149|2.38232374|2.37409900|2.35037716|2.39781915|

With stream 5297, shuffle beat both controls at seed 83 and lost to both at 149 (2/4 required wins). Positions differing from the conditional mean remained 1,062 and 1,368. Do not select stream 5271 retrospectively. Stop without GPU promotion.

The macro trainer's epoch-zero packing replay on two disjoint 64-session TRAIN panels found all eligible argument occurrences in sequence-role groups with nonconstant weights. Counts for panels 1/2 were 122,281/126,783 at 16K and 222,093/205,229 at 32K. Within-role RMS deviations ranged 0.548–0.594; maximum normalized weights ranged 4.13–5.55. These are sampled packed occurrences, not unique targets across lengths; membership in a variable group does not imply every draw changes a token's weight. See exposure.json for exact counts and trainer digest. Exposure does not establish long-context quality or GPU timing. Training and audit launcher exited 0.
