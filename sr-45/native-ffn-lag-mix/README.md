# Learned FFN lag interpolation (35a45c8)

One newly trained treatment per fixture. No-shift and fixed-shift endpoints are from the previous paired fits, not retrained here. Each treatment matched its no-shift control on initial common tensors, initial packed hidden output, tokenizer bytes, and all 96 training batch hashes. Two zero-initialized tanh coefficients in each of 24 blocks let the first two quarter-channel groups move toward the preceding one or two normalized FFN inputs. Values and gradients matched a document-local oracle. Saved scorers passed prefix/repeat and tokenizer checks.

| Seed | Argument bytes | No shift | Fixed shift | Learned mix | Mix − no shift [95% paired-session interval] | Wins | First four calls | Later calls | Learned coefficient range |
|---:|---:|---:|---:|---:|---|---:|---|---|---|
| 23 | 171,816 | 3.379235 | 3.363048 | 3.389156 | +0.009921 [-0.000502,+0.022757] | 3/12 | 2.581082 → 2.593584 | 3.406582 → 3.416415 | -0.0697 to 0.3076 |
| 1 | 174,255 | 3.340036 | 3.346997 | 3.332663 | -0.007373 [-0.015051,-0.000521] | 9/12 | 2.853955 → 2.824462 | 3.357807 → 3.351243 | -0.0714 to 0.2507 |

The learned mixture improved seed 1 but regressed seed 23, reversing the fixed shift's ordering relative to no shift. Neither cleared the required 0.01 reduction on both fixtures. Do not promote. Single fits, reused TRAIN fixtures, not seed uncertainty or official Dev evidence.
