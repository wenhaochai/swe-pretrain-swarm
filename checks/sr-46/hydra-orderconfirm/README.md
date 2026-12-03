# The trigram-heavy result did not confirm

New panel relative to `../hydra-orderwidth`: 48 fit repositories, 16 held out, 9,059 literal tool-argument bytes. Exact same panel as `../hydra-rowconfirm`. The equal-width control was retrained and its predictions' per-repo bit sums exactly reproduced the archived control on both seeds.

| Delta argument BPB versus equal (lower better) | Seed 46111 | Seed 46112 | Mean | Repository wins after averaging seeds |
|---|---:|---:|---:|---:|
| Bigram-heavy | −0.013125 | +0.003049 | −0.005038 | 10/16 |
| Trigram-heavy | −0.020576 | +0.034408 | +0.006916 | 6/16 |

Original trigram-heavy mean delta was −0.032536. Both unequal allocations now split by seed. Keep equal-width heads; no case for promoting the best original point estimate. Reproduce with `python3 -I -B run.py NEW_JSON` with the source and original input locations pinned in `inputs.sha256`. `paired.json` includes complete per-repo totals and contrasts. Data are train-only; no official scores or adapted/learned artifacts here.
