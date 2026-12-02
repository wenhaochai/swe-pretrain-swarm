# Is depth variation necessary to match the descending schedule here? (de4c232)

Train two additional six-block native Qwen models on the same seed-1 TRAIN fixture as native-window-confirm: all five local layers have window 16 or all have window 128. Layer six stays global; 128 updates / 262,144 packed positions per arm, T1024→2048. The two new arms passed exact initialized tensor, runtime-tokenizer and 128 packed-batch hash parity. Reuse the recorded flat64 and descending endpoints from 9dcb5311. All models scored the same 298,695 argument bytes on 12 held sessions with distinct repo keys excluded from the fit. This reuses the confirmation fixture, not a third independent split.

| Local windows | Initial BPB | Final BPB | First four calls | Later calls |
|---|---:|---:|---:|---:|
| 16 throughout | 5.081722 | 2.913531 | 2.032841 | 2.930000 |
| 64 throughout (reference) | 5.059101 | 2.964372 | 2.163828 | 2.979341 |
| 128 throughout | 5.057577 | 2.980034 | 2.224321 | 2.994166 |
| 128,96,48,32,16 (reference) | 5.058276 | 2.913439 | 2.062951 | 2.929343 |

Flat16 beat flat128 by 0.066503 BPB (12/12 sessions), and flat64 by 0.050840 (12/12). Flat16 minus descending was +0.000092 (8/12 sessions better; paired-session bootstrap interval [−0.009772,+0.008598], conditional on these fits). Narrow windows alone matched the point gain on this fixture; depth variation is not established as its cause. Flat16 did not meet the preregistered 0.01 improvement over descending. No replacement GPU run. The attention work differs; actual Hopper throughput, long-context quality, and equivalence outside this miniature are unmeasured.
