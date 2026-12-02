# Put global attention at the midpoint of each six blocks? (c8107a1)

The native Qwen parent uses five sliding blocks then one full-attention block. We changed the modulo phase to put the full block third instead of sixth, leaving three sliding blocks to process information retrieved from across the window. Both have one global and five local masks (local window 64), the same parameter tensors and RoPE throughout. Verified the actual attention windows, bit-identical initialized checkpoint tensors, identical fitted tokenizer bytes and an exact replay of the earlier control's final measurements.

Both CPU arms trained for 64 updates and 65,536 positions, T256→512. Fit TRAIN sessions 320:352; evaluate all 188,174 argument bytes of 12 held sessions with distinct nonempty repository keys excluded from fit. This is a replay of the previous tied-value fixture, not independent replication.

| Argument BPB | Full at 6 | Full at 3 |
|---|---:|---:|
| All, initialized | 5.354154 | 5.349146 |
| All, trained | 3.710071 | 3.703672 |
| First four calls, trained | 3.218386 | 3.254488 |
| Remaining calls, trained | 3.725353 | 3.717632 |

Treatment minus control at the endpoint: −0.006400, 8/12 sessions better; conditional paired-session 95% interval [−0.014017,+0.003561]. A −0.005009 difference was already present at initialization despite identical weights: moving the mask changes the function. The midpoint gained only ~0.00139 BPB more over training. It passed the 8-session condition but missed the preregistered 0.01 primary improvement. Do not promote. Not an H100 throughput measurement or 32K Dev result.
