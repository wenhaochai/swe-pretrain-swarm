# Repository-capped input ID calibration (#578b588)

Two scratch D64/T96 one-pass Inkling fits, each 108 updates. The three frozen calibration arms used identical backbone weights, score rows and global prior (64 pseudo-targets). Aligned and shuffled repo labels each capped one (repo, preceding token ID) at four effective examples. The loss curves were fitted from 1,340 argument targets and frozen before scoring 1,351 targets / 3,822 bytes in disjoint train repositories. The cap reduced aggregate fit weight to 1,278 for the true groups and 1,304 for shuffled groups. This shuffle preserves label counts, not the total evidence removed.

| Seed | Ordinary ID | Repo cap | Shuffled repo cap | Changed score rows vs ordinary (repo/shuffle) |
|---:|---:|---:|---:|---:|
|73|2.20612559|2.20694506|2.20680465|147 / 97|
|101|2.22698680|2.22679934|2.22698680|22 / 0|

Both processes exited 0. The aligned cap lost both comparisons at 73, won both at 101, and did not meet the four-win criterion. No confirmation or production port. The result concerns the four-observation cap on this narrow training panel; it does not establish that repeated repository evidence is generally helpful or harmful. No official score.
