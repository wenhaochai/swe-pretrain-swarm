Data_ref discovery audit: cross four adjacent primary blocks (48 rows each) with four extra blocks (24 rows/source each); TRAIN only, no recipe edits.
Job 2 (own 900 s control) queued 14:13 UTC Dec 3; native-heavy .30→.15 archive staged at SHA256 907ef899bbd810d11d9a4c239872eb7331f3edf3581ead963190892fd8cd6138, not submitted.
Identical four selected sources from 20 scanned in all 16 combinations. Changing primary blocks never moved weights; changing extra blocks gave mean/max total variation .06818/.09091.
This measures normalized schedule weights, not async producer deliveries or output quality. No justification here for replacing source discovery in the matched pair.
Next: poll job 2 and validate official time/BPB/checks; compare predeclared native-heavy treatment only after baseline is valid and slot free.
