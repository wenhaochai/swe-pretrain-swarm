# Keep the stock MLP input

| Seed | Stock BPB | Direct BPB | Permuted BPB | Direct gate RMS | Permuted gate RMS |
|---:|---:|---:|---:|---:|---:|
| 57 | 2.22981408 | 2.24256725 | 2.24673130 | 0.17780165 | 0.05203304 |
| 163 | 2.22818264 | 2.23312950 | 2.24182449 | 0.17628004 | 0.10313797 |

All six scratch fits trained for 108 matched updates and scored the same 1,351 held-out argument targets (3,822 bytes) from `/data/train`. Both shortcut variants matched the stock initial hidden states exactly on the fixture for each seed, and all 12 gates became nonzero in each fit. Direct beat the permuted control twice but lost to stock twice (2/4 required strict wins). Do not port this zero-initialized shortcut on this evidence. This narrow-model screen does not overturn the official matched-wall result for the other recipe.
