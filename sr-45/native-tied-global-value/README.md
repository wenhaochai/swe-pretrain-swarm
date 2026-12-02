# Tied lexical values in global attention only (7fca46e)

Normalize the current token's input embedding over channels, take its first `KV * hd` channels and reshape as KV heads. Add these values to the contextual V before global attention using one trainable tanh gain per KV head (zero at initialization). No learned vocabulary table or extra projection. Sliding attention is unchanged. In this six-layer native Qwen miniature only the sixth layer is global. The gain routes lexical information from source tokens through the normal causal attention; it does not add an output distribution.

Control and treatment trained from scratch for 64 matched updates / 65,536 input positions on TRAIN sessions 320:352, using the same tokenizer bytes and T256→512 schedule. All measured initial metrics matched exactly. The 12 held sessions each had a distinct nonempty repo key excluded from this fit. None of these held keys appeared in the previous 128:160 fit or its held set. Scored all 188,174 held argument bytes.

| BPB | Standard | Tied lexical V |
|---|---:|---:|
| All arguments at initialization | 5.354154 | 5.354154 |
| All arguments after 64 updates | 3.710071 | 3.710048 |
| First four calls, final | 3.218386 | 3.224396 |
| Remaining calls, final | 3.725353 | 3.725142 |

The gains learned (+0.03688, −0.08752), but final BPB changed by only −0.000024; 6/12 sessions improved. Conditional paired-session bootstrap interval [−0.001626,+0.001365]. Both models learned, neither preregistered promotion threshold passed. Do not stage this variant. This does not test independent value embeddings in all layers, a full-size 32K model, or official Dev performance.
