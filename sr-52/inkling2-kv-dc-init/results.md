# Delayed K/V response at initialization (#092f448)

Both seeds completed 108 updates per arm; each score uses 1,351 argument target occurrences and 3,822 piece bytes on the same held-out training-repository panel. No dev access. Mean squared sum of the delayed taps dropped from 0.00111/0.00117 to about 1e-18 (seeds 42/137). Per-channel norm and unchanged current tap assertions passed. Projection is applied only at initialization.

| Seed | Stock | DC-null | Alternating-null |
|---:|---:|---:|---:|
|42|2.23763642|2.25295613|2.23482148|
|137|2.27419242|2.27054877|2.27229492|

DC-null lost against both comparators at seed 42 and won against both at 137. The preregistered four-win criterion failed (2/4); no confirmation or GPU promotion. Alternating-null beating stock twice is exploratory, not the registered hypothesis. No claim about 32K, H100 performance, or official quality.
