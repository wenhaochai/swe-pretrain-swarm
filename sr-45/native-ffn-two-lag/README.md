# Two-lag FFN input on the job 10 trunk (95e7245)

Shift one quarter of normalized FFN input channels one token back and another quarter two tokens back, zeroing missing history per document. No change to attention or parameter count. Each comparison freshly fits both arms at 96 updates/98,304 input positions; initial tensors, tokenizer bytes and all training batch hashes match. The two fixtures have disjoint repository sets. Both controls replayed stored endpoints exactly. Shift values and gradients passed the independent document boundary oracle; saved scorers passed offsets, roundtrip, causality and repeat checks.

| Seed | Held argument bytes | Control → shift BPB | Paired change [95% session interval] | Wins | First four calls | Later calls |
|---|---:|---|---|---|---|---|
| 23 | 171,816 | 3.379235 → 3.363048 | -0.016186 [-0.032669, -0.000144] | 9/12 | 2.581082 → 2.390586 | 3.406582 → 3.396368 |
| 1 | 174,255 | 3.340036 → 3.346997 | +0.006961 [-0.012331, +0.026556] | 4/12 | 2.853955 → 2.754076 | 3.357807 → 3.368674 |

Both fixtures improved on early calls, but the larger later-call slice reversed on confirmation. The pooled improvement and win count did not replicate. Do not promote the isolated shift. These are TRAIN miniatures, not official Dev or a test of the entire sr-12 multishift/conv trunk. Intervals condition on the fitted arms.
