# Retain the stock final depth readout

At 108 matched updates, giving the latest depth source twice the prior odds lost to both controls at both seeds (0/4 required strict wins). The earliest-source prior also lost to stock twice.

| Seed | Stock BPB | Latest prior | Earliest prior |
|---:|---:|---:|---:|
| 57 | 2.22981408 | 2.24438254 | 2.23060299 |
| 163 | 2.22818264 | 2.24373494 | 2.23783954 |

Each arm scored the same 1,351 held-out argument targets (3,822 bytes) from `/data/train`. All six fits recorded one final read per forward (124 reads). Both workers passed zero-bias output/gradient parity and analytical source-weight checks. CPU evidence only; no production change.
