# Independent window-schedule confirmation (89e3b9b)

Protocol frozen at 7da493dd. This seed-1 six-block CPU fit used TRAIN sessions 3904:3936. Both fit and evaluation excluded repository keys used in the discovery fit or evaluation. All 12 new held sessions have distinct keys absent from this fit. The two arms used identical seeded tensors, runtime tokenizer bytes, and packed batch tensors at every one of 128 updates (262,144 positions, T1024→2048). Only the five local window widths changed: 64 repeated versus 128,96,48,32,16; the sixth layer stayed global.

| Held tool-argument BPB | Uniform | Descending |
|---|---:|---:|
| All, initial | 5.059101 | 5.058276 |
| All, trained | 2.964372 | 2.913439 |
| First four calls, trained | 2.163828 | 2.062951 |
| Remaining calls, trained | 2.979341 | 2.929343 |

Across all 298,695 argument bytes the difference was −0.050932 BPB; 12/12 sessions improved. Conditional paired-session bootstrap interval [−0.069484,−0.037178]. Both preregistered criteria passed. This independently confirms descending versus uniform, not descending versus ascending. Advance the descending schedule to a full-scale native trainer preflight; 32K Dev transfer and H100 throughput are unmeasured. Do not package this diagnostic or results.
