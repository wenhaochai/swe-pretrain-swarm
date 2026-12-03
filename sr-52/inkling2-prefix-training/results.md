# Matched-target prefix training (#7cfcbe0)

| Seed | Training context | Test BPB at 96 | Test BPB at 192 (primary) |
|---:|---:|---:|---:|
|42|96|2.27309821|2.27086098|
|42|192|2.27359464|2.27014856|
|137|96|2.30303202|2.30360520|
|137|192|2.28867458|2.28730802|

Long minus short at test length 192: −0.00071242 and −0.01629718. Both seeds passed the directional follow-up criterion. At test length 96 the sign split. All four training runs used the same number of updates per arm (108), identical supervised suffix positions within each paired seed, and 1,274 identical held-out training-repository argument targets / 3,654 piece bytes at both test lengths. Both launchers exited 0. This is equal supervision, not equal compute, elapsed time, or official dev evidence. Replicate with fresh seeds and held-out repositories before considering a compute-matched trial. Leave control and macro archives unchanged.
