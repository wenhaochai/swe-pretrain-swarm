# Independent loss-normalization confirmation (#cfe25d4)

Both processes exited 0. Each arm scored the same 1,411 argument targets / 4,020 tokenizer-piece bytes on held-out training repositories, disjoint from the discovery panel. Lower BPB is better.

| Seed | Ordinary | Fixed denominator | Permuted scales |
|---:|---:|---:|---:|
|83|2.47514449|2.46706564|2.46474486|
|149|2.38232374|2.39012817|2.39318222|

Fixed normalization beat ordinary but lost to permuted at 83. At 149 it beat permuted but lost to ordinary. It beat both at neither confirmation seed; stop without promotion. These are T96 CPU results, not official BPB. Official macro job 1 changes only the tokenizer.
