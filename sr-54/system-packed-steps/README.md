# Does the combined system-body transfer preserve fixed CPU updates?

Claim `67823b1`. `python3 -IB check.py` runs the two pinned trainers against `/data/train` in fresh temporary output directories; the check adapts `sr-54/system-role-steps@0a2efdf2`. Each arm fits its own V32768 tokenizer at seed 1 (2800 docs, 4096-token slices, 48 MiB cap). Compare the original sr-53 trainer with the packed decoder + unchanged sr-56 role mixin. Train for eight fixed CPU updates on the reduced 160-session schedule, batch 2, context 256, width 64, two layers, pointer/EMA/dynamic evaluation disabled. Require identical serialized tokenizer with fitted system body, step loss/argument NLL at the logged precision, and model state tensor bytes. Not an optimizer-state test or estimate of official throughput or quality. No archive or official job.

## Result

Both arms finished. The independent seed-1 tokenizers were byte-identical and learned one system-body symbol. All eight logged loss/argument-NLL pairs matched. Argument NLL was nonzero on steps 5–7 (10.4272, 10.8596, 10.6489); the zero logged on the final step is not evidence of perfect argument prediction. All 62 saved model tensors had identical shapes, dtypes and raw bytes after the eighth update. This confirms fixed-update equality on this fixture only; the candidate has no judged score.
